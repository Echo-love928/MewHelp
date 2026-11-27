import asyncio
from collections.abc import AsyncGenerator
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from weakref import WeakValueDictionary

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.state import CompiledStateGraph

from app.config import settings
from app.db import repository
from app.graph.build import build_graph
from app.graph.state import ConversationState

_graph: CompiledStateGraph | None = None
_turn_locks: WeakValueDictionary[int, asyncio.Lock] = WeakValueDictionary()
REPLY_NODES = {"chitchat_reply", "complaint_reply", "fallback_reply"}


class ConversationNotFound(Exception):
    pass


@asynccontextmanager
async def graph_lifespan():
    global _graph
    path = settings.checkpointer_db_path
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(path) as saver:
        await saver.setup()
        _graph = build_graph(checkpointer=saver)
        try:
            yield
        finally:
            _graph = None


def get_graph() -> CompiledStateGraph:
    if _graph is None:
        raise RuntimeError("工作流尚未初始化")
    return _graph


async def _history_from_mysql(conversation_id: int) -> list[HumanMessage | AIMessage]:
    messages = []
    for row in await repository.list_messages(conversation_id):
        if row.role == "user" and row.content:
            messages.append(HumanMessage(row.content))
        elif row.role == "assistant" and row.content and not row.tool_calls:
            messages.append(AIMessage(row.content))
    return messages


@asynccontextmanager
async def _prepare_turn(user_id: str, message: str, conversation_id: int | None):
    graph = get_graph()
    cid = conversation_id if conversation_id is not None else await repository.create_conversation(user_id)
    async with _turn_locks.setdefault(cid, asyncio.Lock()):
        config = {"configurable": {"thread_id": str(cid)}, "recursion_limit": 2 * settings.max_agent_steps + 8}
        history = []
        if conversation_id is not None:
            conversation = await repository.get_conversation(cid)
            if conversation is None or conversation.user_id != user_id:
                raise ConversationNotFound(cid)
            if not (await graph.aget_state(config)).values.get("messages"):
                history = await _history_from_mysql(cid)
        await repository.append_message(cid, "user", content=message)
        graph_input = ConversationState(
            messages=[*history, HumanMessage(message)], user_id=user_id, conversation_id=cid,
            evidence="", citations=[], evidence_strong=False, low_confidence_source=None,
            low_confidence_reason=None, answer="", steps=0, tokens_used=0, suggested_actions=[],
            tool_calls=[], tool_results=[],
        )
        yield graph, graph_input, config


async def run_turn(user_id: str, message: str, conversation_id: int | None) -> dict:
    async with _prepare_turn(user_id, message, conversation_id) as (graph, graph_input, config):
        state = await graph.ainvoke(graph_input, config)
        return {"conversation_id": graph_input["conversation_id"], "state": state}


async def stream_turn(user_id: str, message: str, conversation_id: int | None) -> AsyncGenerator[dict, None]:
    actions = []
    chunks = []
    sent_citations = []
    async with _prepare_turn(user_id, message, conversation_id) as (graph, graph_input, config):
        async with aclosing(graph.astream(graph_input, config, stream_mode=["messages", "updates"])) as stream:
            async for mode, payload in stream:
                if mode == "messages":
                    msg, metadata = payload
                    if metadata.get("langgraph_node") == "agent_llm" and msg.text:
                        chunks.append(msg.text)
                    continue

                for node, update in payload.items():
                    if not isinstance(update, dict):
                        continue
                    if node == "agent_llm":
                        # Some models emit text before deciding to call a tool. Release only the final step.
                        if answer := update.get("answer"):
                            for chunk in (chunks if "".join(chunks) == answer else [answer]):
                                yield {"type": "delta", "text": chunk}
                        elif update["steps"] < settings.max_agent_steps:
                            for call in update["messages"][0].tool_calls:
                                if call["name"] != "create_ticket":
                                    yield {"type": "tool", "name": call["name"]}
                        chunks.clear()
                    if node in REPLY_NODES:
                        yield {"type": "delta", "text": update["answer"]}
                    citations = update.get("citations")
                    if citations and citations != sent_citations:
                        sent_citations = citations
                        yield {"type": "citations", "items": citations}
                    if "suggested_actions" in update:
                        actions = update["suggested_actions"]

    if actions:
        yield {"type": "actions", "items": actions}
    yield {"type": "done", "conversation_id": graph_input["conversation_id"]}
