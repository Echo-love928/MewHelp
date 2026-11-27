import asyncio
from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import dataclass
from uuid import uuid4
from weakref import WeakValueDictionary

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolCall

from app.config import settings
from app.core.llm import get_chat_model
from app.core.memory import trim_history
from app.core.prompts import AGENT_SYSTEM, RAG_REFUSAL
from app.core.rag import answer_messages, format_evidence
from app.db import repository
from app.tools.infra import ToolRun, execute_tool_call, tool_error
from app.tools.registry import get_all_tools


class ConversationNotFound(Exception):
    pass


_turn_locks: WeakValueDictionary[int, asyncio.Lock] = WeakValueDictionary()


@dataclass
class AgentResult:
    conversation_id: int
    answer: str
    tool_calls: list[ToolCall]
    tool_runs: list[ToolRun]


@dataclass
class _PreparedTurn:
    conversation_id: int
    raw_question: str
    messages: list[BaseMessage]
    first_reply: AIMessage
    tool_runs: list[ToolRun]

    def final_context(self) -> list[BaseMessage]:
        return [*self.messages, self.first_reply, *(run.tool_message for run in self.tool_runs)]

    def rag_refusal(self) -> bool:
        successful = [run for run in self.tool_runs if run.ok]
        return bool(successful) and all(run.low_confidence_source for run in successful)

    def generation(self, default_model: BaseChatModel) -> tuple[BaseChatModel, list[BaseMessage]]:
        if all(run.name == "query_faq" and run.citations for run in self.tool_runs):
            citations = [item for run in self.tool_runs for item in run.citations]
            return get_chat_model(rag=True), answer_messages(self.raw_question, citations)
        return default_model, self.final_context()


async def _prepare_turn(
    user_id: str, message: str, conversation_id: int | None, model: BaseChatModel
) -> AsyncGenerator[str | _PreparedTurn, None]:
    """Yield tool names before execution and keep the turn locked through the final reply."""
    if conversation_id is None:
        conversation_id = await repository.create_conversation(user_id)

    async with _turn_locks.setdefault(conversation_id, asyncio.Lock()):
        conversation = await repository.get_conversation(conversation_id)
        if conversation is None or conversation.user_id != user_id:
            raise ConversationNotFound(conversation_id)

        await repository.append_message(conversation_id, "user", content=message)
        history: list[BaseMessage] = []
        for row in await repository.list_messages(conversation_id):
            if row.role == "user":
                history.append(HumanMessage(row.content or ""))
            elif row.role == "assistant" and row.content and not row.tool_calls:
                history.append(AIMessage(row.content))
        messages = [SystemMessage(AGENT_SYSTEM), *trim_history(history, settings.token_budget)]

        reply: AIMessage = await model.bind_tools(get_all_tools()).ainvoke(messages)
        calls, invalid_ids = _normalize_calls(reply)
        reply = reply.model_copy(update={"tool_calls": calls, "invalid_tool_calls": []})
        if not calls and not reply.text:
            raise ValueError("Empty model response")
        await repository.append_message(
            conversation_id, "assistant", content=reply.text or None, tool_calls=calls or None
        )

        for call in calls:
            yield call["name"]

        runs = await asyncio.gather(*(
            _run_tool(call, conversation_id, invalid_ids) for call in calls
        ))
        citation_offset = 0
        recorded_sources = set()
        for run in runs:
            if run.low_confidence_source and run.low_confidence_source not in recorded_sources:
                await repository.insert_low_confidence(
                    conversation_id, message, run.low_confidence_source, run.low_confidence_reason,
                )
                recorded_sources.add(run.low_confidence_source)
            if run.citations:
                for item in run.citations:
                    citation_offset += 1
                    item["n"] = citation_offset
                run.tool_message.content = "证据充足，请据编号证据回答。\n\n" + format_evidence(run.citations)
            await repository.append_message(
                conversation_id, "tool", content=run.tool_message.content,
                tool_call_id=run.tool_call_id,
            )
        yield _PreparedTurn(conversation_id, message, messages, reply, runs)


def _normalize_calls(reply: AIMessage) -> tuple[list[ToolCall], set[str]]:
    calls: list[ToolCall] = []
    invalid_ids: set[str] = set()
    seen: set[str] = set()
    for call in [*reply.tool_calls, *reply.invalid_tool_calls]:
        call_id = call.get("id")
        if not call_id or len(call_id) > 64 or call_id in seen:
            call_id = f"call_{uuid4().hex}"
        seen.add(call_id)
        args = call.get("args")
        if not isinstance(args, dict):
            invalid_ids.add(call_id)
            args = {}
        calls.append(ToolCall(name=call.get("name") or "unknown", args=args, id=call_id, type="tool_call"))
    return calls, invalid_ids


async def _run_tool(call: ToolCall, conversation_id: int, invalid_ids: set[str]) -> ToolRun:
    if call["id"] in invalid_ids:
        return tool_error(call["id"], call["name"], "参数不是有效的 JSON 对象")
    if call["name"] == "query_faq":
        return await execute_tool_call(call, conversation_id, timeout=75)
    return await execute_tool_call(call, conversation_id)


async def run_agent_turn(
    user_id: str, message: str, conversation_id: int | None = None, model: BaseChatModel | None = None
) -> AgentResult:
    model = model if model is not None else get_chat_model()
    async with aclosing(_prepare_turn(user_id, message, conversation_id, model)) as steps:
        async for step in steps:
            if isinstance(step, str):
                continue
            answer = step.first_reply.text
            if step.tool_runs:
                if step.rag_refusal():
                    answer = RAG_REFUSAL
                else:
                    generator, context = step.generation(model)
                    answer = (await generator.ainvoke(context)).text
                if not answer:
                    raise ValueError("Empty model response")
                await repository.append_message(step.conversation_id, "assistant", content=answer)
            return AgentResult(step.conversation_id, answer, step.first_reply.tool_calls, step.tool_runs)
    raise AssertionError("No prepared turn")


async def stream_agent_turn(
    user_id: str, message: str, conversation_id: int | None = None, model: BaseChatModel | None = None
) -> AsyncGenerator[dict, None]:
    model = model if model is not None else get_chat_model()
    async with aclosing(_prepare_turn(user_id, message, conversation_id, model)) as steps:
        async for step in steps:
            if isinstance(step, str):
                yield {"type": "tool", "name": step}
                continue
            if step.tool_runs:
                chunks: list[str] = []
                citations = [item for run in step.tool_runs for item in run.citations]
                if citations:
                    yield {"type": "citations", "items": citations}
                if step.rag_refusal():
                    chunks.append(RAG_REFUSAL)
                    yield {"type": "delta", "text": RAG_REFUSAL}
                else:
                    generator, context = step.generation(model)
                    async with aclosing(generator.astream(context)) as stream:
                        async for chunk in stream:
                            if chunk.text:
                                chunks.append(chunk.text)
                                yield {"type": "delta", "text": chunk.text}
                if not chunks:
                    raise ValueError("Empty model response")
                await repository.append_message(step.conversation_id, "assistant", content="".join(chunks))
            else:
                yield {"type": "delta", "text": step.first_reply.text}
            yield {"type": "done", "conversation_id": step.conversation_id}
