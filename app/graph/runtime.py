import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from weakref import WeakValueDictionary

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, Interrupt

from app.config import settings
from app.core import budget, memory, observability, summarizer
from app.db import repository
from app.graph.build import build_graph
from app.graph.state import ConversationState

_graph: CompiledStateGraph | None = None
_turn_locks: WeakValueDictionary[int, asyncio.Lock] = WeakValueDictionary()
logger = logging.getLogger("uvicorn.error.ch07.runtime")
REPLY_NODES = {"script_reply", "complaint_reply", "fallback_reply"}
ACTION_TOOLS = {"create_ticket", "submit_refund"}


class ConversationNotFound(Exception):
    pass


class InvalidResumeAction(Exception):
    pass


@asynccontextmanager
async def graph_lifespan():
    global _graph
    context_budget = budget.compute()
    level = logging.INFO if context_budget.healthy else logging.WARNING
    logger.log(level, "context budget %s", budget.describe(context_budget))
    path = settings.checkpointer_db_path
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(path) as saver:
        await saver.setup()
        _graph = build_graph(checkpointer=saver)
        callback = observability.graph_callback()
        if callback is not None:
            _graph = _graph.with_config({"callbacks": [callback], "run_name": "MewHelp"})
        try:
            yield
        finally:
            await summarizer.cancel_pending_summaries()
            _graph = None
            if callback is not None:
                try:
                    await asyncio.to_thread(callback.client.flush)
                except Exception as exc:
                    logger.warning("Langfuse flush 失败（%s）", type(exc).__name__)


def get_graph() -> CompiledStateGraph:
    if _graph is None:
        raise RuntimeError("工作流尚未初始化")
    return _graph


async def _history_from_mysql(conversation_id: int) -> list[HumanMessage | AIMessage]:
    messages = []
    for row in await repository.list_messages(conversation_id):
        if row.role == "user" and row.content:
            messages.append(HumanMessage(row.content, id=f"db-{row.id}"))
        elif row.role == "assistant" and row.content and not row.tool_calls:
            messages.append(AIMessage(row.content, response_metadata={"db_msg_id": row.id}))
    return messages


def _config(cid: int) -> dict:
    return {"configurable": {"thread_id": str(cid)}, "recursion_limit": 2 * settings.max_agent_steps + 10,
            "metadata": observability.turn_metadata(cid)}


async def feedback_snapshot(cid: int, question: str) -> list[dict] | None:
    async with _turn_locks.setdefault(cid, asyncio.Lock()):
        state = (await get_graph().aget_state(_config(cid))).values
        latest = next((msg for msg in reversed(state.get("messages", [])) if isinstance(msg, HumanMessage)), None)
        if latest is not None and latest.text == question:
            # Previous checkpoints have citations but no dedicated snapshot field.
            if "retrieved_snapshot" in state:
                return state["retrieved_snapshot"]
            return state.get("citations", [])[:3] or None
        return None


def _graph_input(
    cid: int, user_id: str, message: str, history: list, msg_id: int,
    summary: str, summary_upto: int, layer1_from: int,
) -> ConversationState:
    return ConversationState(
        messages=[*history, HumanMessage(message, id=f"db-{msg_id}")], user_id=user_id, conversation_id=cid,
        summary=summary, summary_upto_msg_id=summary_upto, layer1_from_msg_id=layer1_from,
        intent="", route="", resolved_query="", intent_confidence=0.0, order_id="", order_data={},
        evidence="", citations=[], evidence_strong=False, evidence_confidence=0.0,
        retrieved_snapshot=None, fallback_source=None, low_confidence_source=None,
        low_confidence_reason=None, answer="", steps=0, tokens_used=0, suggested_actions=[],
        tool_calls=[], tool_results=[],
    )


def _pending_interrupt(interrupts: tuple[Interrupt, ...]) -> Interrupt | None:
    return next((item for item in interrupts if isinstance(item.value, dict)
                 and item.value.get("type") in {"select_order", "confirm_ticket"}), None)


@asynccontextmanager
async def _prepare_turn(user_id: str, message: str, conversation_id: int | None):
    graph = get_graph()
    cid = conversation_id if conversation_id is not None else await repository.create_conversation(user_id)
    async with _turn_locks.setdefault(cid, asyncio.Lock()):
        config = _config(cid)
        history = []
        summary, summary_upto, layer1_from = "", 0, 0
        if conversation_id is not None:
            conversation = await repository.get_conversation(cid)
            if conversation is None or conversation.user_id != user_id:
                raise ConversationNotFound(cid)
            if not (await graph.aget_state(config)).values.get("messages"):
                history = await _history_from_mysql(cid)
            summary = conversation.summary or ""
            summary_upto = conversation.summary_upto_msg_id or 0
            layer1_from = conversation.layer1_from_msg_id or 0
        msg_id = await repository.append_message(cid, "user", content=message)
        with observability.capture_turn_trace():
            yield graph, _graph_input(cid, user_id, message, history, msg_id,
                                      summary, summary_upto, layer1_from), config


@asynccontextmanager
async def _prepare_resume(
    cid: int, order_id: str | None, confirmed: bool | None, user_id: str | None, interrupt_id: str | None,
):
    graph = get_graph()
    async with _turn_locks.setdefault(cid, asyncio.Lock()):
        conversation = await repository.get_conversation(cid)
        if conversation is None or (user_id is not None and conversation.user_id != user_id):
            raise ConversationNotFound(cid)
        config = _config(cid)
        snapshot = await graph.aget_state(config)
        config["metadata"] = observability.turn_metadata(
            cid, snapshot.values.get("intent", ""), snapshot.values.get("intent_confidence", 0.0),
        )
        pending = _pending_interrupt(snapshot.interrupts)
        if pending is None or (interrupt_id is not None and interrupt_id != pending.id):
            raise InvalidResumeAction("这项操作已失效，请重新发起。")
        if pending.value["type"] == "select_order":
            if confirmed is not None or not any(item["order_id"] == order_id for item in pending.value["orders"]):
                raise InvalidResumeAction("请从当前订单列表中选择一笔订单。")
            value = order_id
        else:
            if order_id is not None or type(confirmed) is not bool:
                raise InvalidResumeAction("请确认提交或取消当前工单。")
            value = {"confirmed": confirmed}
        with observability.capture_turn_trace():
            yield graph, Command(resume=value), config


def _turn_result(cid: int, state: dict) -> dict:
    pending = _pending_interrupt(state.get("__interrupt__", ()))
    payload = None
    if pending:
        payload = (pending.value["orders"] if pending.value["type"] == "select_order"
                   else {**pending.value, "interrupt_id": pending.id})
    return {"conversation_id": cid, "state": state, "interrupt": payload}


async def settle_layers(cid: int, state: ConversationState) -> None:
    try:
        messages = state.get("messages", [])
        summary_upto = state.get("summary_upto_msg_id", 0)
        boundary = state.get("layer1_from_msg_id", 0)
        layer1_budget = int(memory.window_budget() * settings.layer1_ratio)
        layer2_tokens, layer1_tokens = memory.layer_tokens(messages, summary_upto, boundary)
        if layer1_tokens > layer1_budget:
            new_boundary = memory.next_layer1_from(messages, summary_upto, layer1_budget)
            if new_boundary > boundary:
                await repository.update_layer1_from(cid, new_boundary)
                logger.info("层1 降级 conv=%s from=%s to=%s tokens=%s budget=%s",
                            cid, boundary, new_boundary, layer1_tokens, layer1_budget)
                layer2_tokens, _ = memory.layer_tokens(messages, summary_upto, new_boundary)
        summarizer.maybe_schedule_summary(cid, layer2_tokens, summary_upto)
    except Exception:
        logger.exception("context settlement failed conv=%s", cid)


async def run_turn(user_id: str, message: str, conversation_id: int | None) -> dict:
    async with _prepare_turn(user_id, message, conversation_id) as (graph, graph_input, config):
        state = await graph.ainvoke(graph_input, config)
        cid = graph_input["conversation_id"]
        if not state.get("__interrupt__"):
            await settle_layers(cid, state)
        return _turn_result(cid, state)


async def resume_turn(
    cid: int, order_id: str | None = None, *, confirmed: bool | None = None,
    user_id: str | None = None, interrupt_id: str | None = None,
) -> dict:
    async with _prepare_resume(cid, order_id, confirmed, user_id, interrupt_id) as (graph, command, config):
        state = await graph.ainvoke(command, config)
        if not state.get("__interrupt__"):
            await settle_layers(cid, state)
        return _turn_result(cid, state)


async def _settle_stream(cid: int, graph, config: dict) -> None:
    try:
        await settle_layers(cid, (await graph.aget_state(config)).values)
    except Exception:
        logger.exception("context snapshot failed conv=%s", cid)


async def _stream_events(graph, graph_input, config, cid: int) -> AsyncGenerator[dict, None]:
    actions = []
    chunks = []
    sent_citations = []
    pending = None
    async with aclosing(graph.astream(graph_input, config, stream_mode=["messages", "updates"])) as stream:
        async for mode, payload in stream:
            if mode == "messages":
                msg, metadata = payload
                if metadata.get("langgraph_node") == "main_agent" and msg.text:
                    chunks.append(msg.text)
                continue

            if "__interrupt__" in payload:
                pending = _pending_interrupt(payload["__interrupt__"])
                continue
            for node, update in payload.items():
                if not isinstance(update, dict):
                    continue
                if node == "main_agent":
                    # Some models emit text before deciding to call a tool. Release only the final step.
                    if answer := update.get("answer"):
                        for chunk in (chunks if "".join(chunks) == answer else [answer]):
                            yield {"type": "delta", "text": chunk}
                    elif update["steps"] < settings.max_agent_steps:
                        for call in update["messages"][0].tool_calls:
                            if call["name"] not in ACTION_TOOLS:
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

    if pending:
        fields = dict(pending.value)
        kind = fields.pop("type")
        if kind == "confirm_ticket":
            fields["interrupt_id"] = pending.id
        yield {"type": "interrupt", "kind": kind, **fields, "conversation_id": cid}
        return
    await _settle_stream(cid, graph, config)
    if actions:
        yield {"type": "actions", "items": actions}
    yield {"type": "done", "conversation_id": cid}


async def stream_turn(user_id: str, message: str, conversation_id: int | None) -> AsyncGenerator[dict, None]:
    async with _prepare_turn(user_id, message, conversation_id) as (graph, graph_input, config):
        async with aclosing(_stream_events(graph, graph_input, config, graph_input["conversation_id"])) as events:
            async for event in events:
                yield event


async def stream_resume(
    cid: int, order_id: str | None = None, *, confirmed: bool | None = None,
    user_id: str | None = None, interrupt_id: str | None = None,
) -> AsyncGenerator[dict, None]:
    async with _prepare_resume(cid, order_id, confirmed, user_id, interrupt_id) as (graph, command, config):
        async with aclosing(_stream_events(graph, command, config, cid)) as events:
            async for event in events:
                yield event
