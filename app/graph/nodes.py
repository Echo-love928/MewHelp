import asyncio
import logging
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolCall, ToolMessage
from langchain_core.messages.ai import UsageMetadata
from langchain_core.outputs import ChatGenerationChunk
from langgraph.types import Overwrite
from pydantic import ValidationError

from app.config import settings
from app.core import intent, retrieval
from app.core.llm import get_chat_model
from app.core.memory import trim_history
from app.core.prompts import AGENT_SYSTEM, CHITCHAT_REPLY, COMPLAINT_REPLY, FALLBACK_REPLY, STEP_LIMIT_REPLY
from app.core.rag import assess_evidence, citations_for, format_evidence
from app.db import repository
from app.graph.routing import confidence_gate, route_by_intent
from app.graph.state import ConversationState
from app.schemas.agent import TicketDraft
from app.tools.infra import ToolRun, execute_tool_call, tool_error
from app.tools.registry import get_all_tools

logger = logging.getLogger("uvicorn.error").getChild(__name__)


class _LatestUsage(BaseCallbackHandler):
    """OpenAI-compatible streams can report cumulative usage on several chunks."""

    run_inline = True
    latest: UsageMetadata | None = None

    def on_llm_new_token(self, token: str, *, chunk: ChatGenerationChunk | None = None, **kwargs) -> None:
        if chunk and getattr(chunk.message, "usage_metadata", None):
            self.latest = chunk.message.usage_metadata


def _split_turn(state: ConversationState) -> tuple[list[AnyMessage], list[AnyMessage]]:
    messages = state["messages"]
    index = next(i for i in range(len(messages) - 1, -1, -1) if isinstance(messages[i], HumanMessage))
    return messages[:index], messages[index:]


def _user_text(state: ConversationState) -> str:
    return _split_turn(state)[1][0].text


def _visible_history(messages: list[AnyMessage]) -> list[AnyMessage]:
    return [msg for msg in messages if isinstance(msg, HumanMessage)
            or (isinstance(msg, AIMessage) and not msg.tool_calls and msg.text)]


def coref(state: ConversationState) -> dict:
    return {"trace": Overwrite({"coref": "passthrough"})}


async def classify_intent(state: ConversationState) -> dict:
    previous, current = _split_turn(state)
    context = "\n".join(f"{msg.type}: {msg.text[:500]}" for msg in _visible_history(previous)[-4:])
    label = await intent.classify(current[0].text, context=context)
    route = route_by_intent({"intent": label})
    return {"intent": label, "route": route, "trace": {"intent": label, "route": route}}


async def forced_rag(state: ConversationState) -> dict:
    query = _user_text(state)
    hits = await retrieval.search_knowledge(query)
    source, reason = await assess_evidence(query, hits)
    trace = {"forced_rag": True, "evidence_top": hits[0].get("rerank_score", 0.0) if hits else 0.0}
    if source:
        return {"evidence_strong": False, "low_confidence_source": source,
                "low_confidence_reason": reason, "trace": trace}
    citations = citations_for(hits)
    return {"evidence_strong": True, "evidence": format_evidence(citations), "citations": citations, "trace": trace}


def confidence_check(state: ConversationState) -> dict:
    return {"trace": {"confidence": confidence_gate(state)}}


def _reply(text: str) -> dict:
    return {"answer": text, "messages": [AIMessage(text)]}


def chitchat_reply(state: ConversationState) -> dict:
    return _reply(CHITCHAT_REPLY)


def complaint_reply(state: ConversationState) -> dict:
    return {**_reply(COMPLAINT_REPLY), "suggested_actions": [
        {"type": "transfer_human"},
        {"type": "create_ticket", "draft": {"ticket_type": "投诉", "description": _user_text(state)[:4000]}},
    ]}


async def fallback_reply(state: ConversationState) -> dict:
    if source := state.get("low_confidence_source"):
        await repository.insert_low_confidence(
            state["conversation_id"], _user_text(state), source, state.get("low_confidence_reason"),
        )
    text = STEP_LIMIT_REPLY if state.get("trace", {}).get("stop") == "step_limit" else FALLBACK_REPLY
    return {**_reply(text), "trace": {"fallback": True}}


def _agent_messages(state: ConversationState) -> list[AnyMessage]:
    previous, current = _split_turn(state)
    system = AGENT_SYSTEM
    if evidence := state.get("evidence"):
        system += "\n\n本轮已完成知识检索。请使用以下编号证据，勿再调用 query_faq。可按需查业务数据。\n" + evidence
    history = trim_history(_visible_history(previous) + current[:1], settings.token_budget)
    return [SystemMessage(system), *(history or current[:1]), *current[1:]]


def _normalize_calls(reply: AIMessage, previous: list[ToolCall]) -> tuple[list[ToolCall], list[str]]:
    calls = []
    invalid_ids = []
    seen = {call["id"] for call in previous}
    for call in [*reply.tool_calls, *reply.invalid_tool_calls]:
        call_id = call.get("id")
        if not call_id or len(call_id) > 64 or call_id in seen:
            call_id = f"call_{uuid4().hex}"
        seen.add(call_id)
        args = call.get("args")
        if not isinstance(args, dict):
            invalid_ids.append(call_id)
            args = {}
        calls.append(ToolCall(name=call.get("name") or "unknown", args=args, id=call_id, type="tool_call"))
    return calls, invalid_ids


async def agent_llm(state: ConversationState) -> dict:
    previous = state.get("tool_calls", [])
    knowledge = state["route"] == "knowledge"
    disabled_tools = {"query_faq"} if knowledge else set()
    if any(item["type"] == "create_ticket" for item in state.get("suggested_actions", [])):
        disabled_tools.add("create_ticket")
    tools = [tool for tool in get_all_tools() if tool.name not in disabled_tools]
    model = get_chat_model(streaming=True, rag=knowledge).bind_tools(tools)
    usage = _LatestUsage()
    reply: AIMessage = await model.ainvoke(_agent_messages(state), config={"callbacks": [usage]})
    if usage.latest:
        reply = reply.model_copy(update={"usage_metadata": usage.latest})
    calls, invalid_ids = _normalize_calls(reply, previous)
    step = state.get("steps", 0) + 1
    tokens = state.get("tokens_used", 0) + (reply.usage_metadata or {}).get("total_tokens", 0)
    trace = {"steps": step, "tokens_used": tokens}
    if calls:
        if step >= settings.max_agent_steps:
            trace["stop"] = "step_limit"
        trace["invalid_calls"] = invalid_ids
        reply = reply.model_copy(update={"tool_calls": calls, "invalid_tool_calls": []})
    elif not reply.text.strip():
        raise ValueError("模型没有返回答复或工具调用")
    return {"messages": [reply], "steps": step, "tokens_used": tokens,
            "tool_calls": [*previous, *calls], "answer": "" if calls else reply.text, "trace": trace}


async def _run_tool(call: ToolCall, state: ConversationState) -> ToolRun:
    call_id, name = call["id"], call["name"]
    if call_id in state.get("trace", {}).get("invalid_calls", []):
        return tool_error(call_id, name, "参数不是有效的 JSON 对象")
    if name == "query_faq":
        if state["route"] == "knowledge":
            return tool_error(call_id, name, "本轮已提供编号证据，请使用现有证据")
        return await execute_tool_call(call, state["conversation_id"], timeout=75, max_retries=0)
    return await execute_tool_call(call, state["conversation_id"])


async def agent_tools(state: ConversationState) -> dict:
    reply = state["messages"][-1]
    calls = reply.tool_calls
    actions = list(state.get("suggested_actions", []))
    citations = list(state.get("citations", []))
    results = list(state.get("tool_results", []))
    recorded = set(state.get("trace", {}).get("faq_low_sources", []))
    messages = []
    business_calls = [call for call in calls if call["name"] != "create_ticket"]
    runs = iter(await asyncio.gather(*(_run_tool(call, state) for call in business_calls)))

    for call in calls:
        if call["name"] == "create_ticket":
            try:
                draft = TicketDraft.model_validate(call["args"])
            except ValidationError:
                run = tool_error(call["id"], call["name"], "请提供有效的工单类别和描述")
            else:
                if not any(item["type"] == "create_ticket" for item in actions):
                    actions.append({"type": "create_ticket", "draft": draft.model_dump()})
                suggestion = ToolMessage(
                    "已提供建工单按钮。工单尚未创建，请告诉用户可点击按钮并结束本轮。",
                    tool_call_id=call["id"], name=call["name"],
                )
                run = ToolRun(call["id"], call["name"], True, suggestion)
        else:
            run = next(runs)
        if run.citations:
            numbered = [{**item, "n": n} for n, item in enumerate(run.citations, len(citations) + 1)]
            citations.extend(numbered)
            run.tool_message.content = format_evidence(numbered)
        source = run.low_confidence_source
        if source and source not in recorded:
            await repository.insert_low_confidence(
                state["conversation_id"], _user_text(state), source, run.low_confidence_reason,
            )
            recorded.add(source)
        messages.append(run.tool_message)
        results.append({"tool_call_id": run.tool_call_id, "name": run.name,
                        "ok": run.ok, "content": run.tool_message.text})

    update = {"messages": messages, "citations": citations, "suggested_actions": actions,
              "tool_results": results, "trace": {"faq_low_sources": sorted(recorded)}}
    if recorded and not citations and not actions and all(result["name"] == "query_faq" for result in results):
        update["trace"]["faq_fallback"] = True
    return update


async def log_node(state: ConversationState) -> dict:
    await repository.append_message(state["conversation_id"], "assistant", content=state["answer"])
    logger.info("ch05 turn conv=%s intent=%s route=%s trace=%s", state["conversation_id"], state["intent"],
                state["route"], state.get("trace", {}))
    return {}
