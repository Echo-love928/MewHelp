import asyncio
import json
import logging
import re
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolCall, ToolMessage
from langchain_core.messages.ai import UsageMetadata
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.runnables.config import ensure_config, merge_configs
from langgraph.types import Overwrite, interrupt

from app.config import settings
from app.core import coref, intent, memory, query_understanding, retrieval
from app.core.confidence import compute_evidence_confidence, snapshot_from_hits
from app.core.llm import get_chat_model
from app.core.prompts import (
    AGENT_SYSTEM, CHITCHAT_REPLY, COMPLAINT_REPLY, FALLBACK_REPLY, OTHER_REPLY,
    REFUND_JUDGE_HINT, STEP_LIMIT_REPLY,
)
from app.core.rag import check_sufficient as assess_evidence, citations_for, format_evidence
from app.db import repository
from app.graph.routing import confidence_gate, route_by_intent
from app.graph.state import ConversationState
from app.tools import business, registry
from app.tools.builtin.refunds import submit_refund
from app.tools.engine import execute_tool_call, validate_args

logger = logging.getLogger("uvicorn.error").getChild(__name__)
context_logger = logging.getLogger("uvicorn.error.ch07.nodes")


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


def _history_window(state: ConversationState) -> tuple[list[AnyMessage], list[AnyMessage]]:
    previous, current = _split_turn(state)
    # Reserve the current turn separately so ReAct steps never move the history boundary.
    window = memory.build_window(
        [*previous, current[0]], state.get("summary_upto_msg_id", 0), state.get("layer1_from_msg_id", 0),
        max_tokens=memory.window_budget() + memory.count_tokens(current[:1]),
    )
    return window[:-1], current


def _recent_history(state: ConversationState, limit: int = 6) -> list[AnyMessage]:
    previous, _ = _history_window(state)
    return _visible_history(previous)[-limit:]


def _history_text(state: ConversationState, max_turns: int = 6) -> str:
    lines = [memory.summary_line(state.get("summary", ""))]
    lines.extend(f"{msg.type}: {msg.text}" for msg in _recent_history(state, max_turns))
    return "\n".join(filter(None, lines))


async def resolve_reference(state: ConversationState) -> dict:
    query = _user_text(state)
    history = _recent_history(state)
    if line := memory.summary_line(state.get("summary", "")):
        history.insert(0, HumanMessage(line))
    elif history and not isinstance(history[0], HumanMessage):
        start = next((i for i, message in enumerate(history) if isinstance(message, HumanMessage)), len(history))
        history = history[start:]
    context_logger.info("history_ctx conv=%s node=coref history=%r",
                        state.get("conversation_id"), [(msg.type, msg.text) for msg in history])
    resolved = await coref.resolve(query, history)
    return {"resolved_query": resolved,
            "trace": Overwrite({"coref": "passthrough" if resolved == query else "rewritten",
                                "resolved_query": resolved})}


async def classify_intent(state: ConversationState) -> dict:
    context = _history_text(state)
    context_logger.info("history_ctx conv=%s node=intent history=%r", state.get("conversation_id"), context)
    result = await intent.classify(state.get("resolved_query") or _user_text(state), context=context)
    label, confidence = result["intent"], result["confidence"]
    route = route_by_intent({"intent": label, "resolved_query": state.get("resolved_query") or _user_text(state)})
    classification = {"intent": label, "intent_confidence": confidence, "route": route}
    return {**classification, "trace": classification}


async def retrieve_knowledge(state: ConversationState) -> dict:
    query = state.get("resolved_query") or _user_text(state)
    hits = await retrieval.search_knowledge(query)
    evidence = compute_evidence_confidence(hits)
    signals = evidence.signals
    summary = (f"score={evidence.score:.4f}, top1={signals['top1_score']:.4f}, "
               f"valid={signals['valid_count']}, margin={signals['margin']:.4f}, "
               f"key_clause={str(signals['key_clause_hit']).lower()}")
    if not hits or evidence.score < settings.evidence_confidence_threshold:
        source, reason = "retrieval_low_conf", "没有召回证据" if not hits else "低于证据置信度阈值"
    else:
        source, reason = await assess_evidence(query, hits)
    update = {"evidence_confidence": evidence.score, "retrieved_snapshot": snapshot_from_hits(hits),
              "trace": {"forced_rag": True, "evidence_confidence": evidence.score, "evidence_signals": signals}}
    if source:
        return {**update, "evidence_strong": False, "fallback_source": source,
                "low_confidence_reason": f"{reason}（{summary}）"}
    citations = citations_for(hits)
    return {**update, "evidence_strong": True, "evidence": format_evidence(citations), "citations": citations}


_ORDER_ID = re.compile(
    r"(?:订单(?:编号|号码|号)?|尾号)\s*(?:是|为)?\s*[:：#]?\s*"
    r"([A-Za-z0-9][A-Za-z0-9_-]{0,63})(?![A-Za-z0-9_-])"
)
_BARE_ORDER_ID = re.compile(r"[0-9]{4,64}")


def _order_ids(text: str) -> set[str]:
    if _BARE_ORDER_ID.fullmatch(text):
        return {text}
    return {value for value in _ORDER_ID.findall(text) if any(char.isdigit() for char in value)}


async def fetch_order(state: ConversationState) -> dict:
    query = state.get("resolved_query") or _user_text(state)
    candidates = _order_ids(query)

    # A rewrite may recover an earlier order number, but it cannot introduce one.
    if state.get("messages"):
        explicit = _order_ids(_user_text(state))
        if explicit:
            candidates = explicit
        else:
            known = _order_ids(state.get("summary", ""))
            for msg in _recent_history(state):
                known.update(_order_ids(msg.text))
            candidates &= known

    if len(candidates) == 1:
        order_id, = candidates
    else:
        orders = business.list_user_orders(state["user_id"])
        order_id = interrupt({"type": "select_order", "orders": orders})
    return {"order_id": order_id, "order_data": business.order_snapshot(order_id),
            "trace": {"fetch_order": {"order_id": order_id}}}


async def retrieve_policy(state: ConversationState) -> dict:
    query = state.get("resolved_query") or _user_text(state)
    order = state["order_data"]
    context = " ".join(filter(None, (order.get("product"), order.get("status"))))
    seed = f"{query}\n订单商品及状态：{context}" if context else query
    queries = await query_understanding.expand_queries(seed)
    groups = await asyncio.gather(*(retrieval.search_knowledge(
        term, content_type="policy", rewrite=query_understanding.QueryRewrite(standard=term, expanded=[]),
    ) for term in queries))
    merged = {}
    for hits in groups:
        for hit in hits:
            current = merged.get(hit["id"])
            if current is None or hit["rerank_score"] > current["rerank_score"]:
                merged[hit["id"]] = hit
    ranked = sorted(merged.values(), key=lambda hit: hit["rerank_score"], reverse=True)
    citations = citations_for(ranked[:settings.retrieval_top_k])
    return {"evidence": format_evidence(citations), "citations": citations,
            "retrieved_snapshot": snapshot_from_hits(ranked),
            "trace": {"forced_rag": True, "retrieve_policy": {"queries": queries, "hits": len(ranked)}}}


def confidence_check(state: ConversationState) -> dict:
    return {"trace": {"confidence": confidence_gate(state)}}


def _reply(text: str) -> dict:
    return {"answer": text, "messages": [AIMessage(text)]}


def script_reply(state: ConversationState) -> dict:
    return _reply(CHITCHAT_REPLY if state["intent"] == "闲聊" else OTHER_REPLY)


def complaint_reply(state: ConversationState) -> dict:
    return {**_reply(COMPLAINT_REPLY), "suggested_actions": [
        {"type": "transfer_human"},
        {"type": "create_ticket", "draft": {"ticket_type": "投诉", "description": _user_text(state)[:4000]}},
    ]}


async def fallback_reply(state: ConversationState) -> dict:
    source = state.get("fallback_source") or state.get("low_confidence_source")
    if source:
        await repository.insert_low_confidence(
            state["conversation_id"], _user_text(state), source, state.get("low_confidence_reason"),
            state.get("retrieved_snapshot"),
        )
    text = STEP_LIMIT_REPLY if state.get("trace", {}).get("stop") == "step_limit" else FALLBACK_REPLY
    result = {**_reply(text), "trace": {"fallback": True}}
    if source or state.get("trace", {}).get("faq_fallback"):
        result["suggested_actions"] = [{"type": "transfer_human"}]
    return result


def _turn_context(state: ConversationState) -> str:
    parts = []
    if summary := memory.summary_system(state.get("summary", "")):
        parts.append(summary.content)
    if (query := state.get("resolved_query")) and query != _user_text(state):
        parts.append(f"本轮问句补全：{query}")
    if state["route"] == "refund_flow":
        order_data = json.dumps(state["order_data"], ensure_ascii=False)
        evidence = state.get("evidence") or "无可用政策证据"
        parts.append(f"{REFUND_JUDGE_HINT}\n\n订单数据：{order_data}\n\n政策证据：\n{evidence}")
    elif evidence := state.get("evidence"):
        parts.append("本轮已完成知识检索。请使用以下编号证据，勿再调用 query_faq。可按需查业务数据。\n" + evidence)
    return "\n\n".join(parts)


def _complete_tool_history(messages: list[AnyMessage]) -> list[AnyMessage]:
    history = []
    pending = None
    expected = set()
    results = {}
    for message in messages:
        if isinstance(message, ToolMessage):
            if pending is not None and message.tool_call_id in expected:
                results[message.tool_call_id] = message
                if results.keys() == expected:
                    history.extend([pending, *results.values()])
                    pending = None
            continue
        pending = None
        if isinstance(message, AIMessage) and message.tool_calls:
            pending = message
            expected = {call["id"] for call in message.tool_calls}
            results = {}
        elif not isinstance(message, SystemMessage):
            history.append(message)
    return history


def _agent_messages(state: ConversationState) -> list[AnyMessage]:
    previous, current = _history_window(state)
    messages = [SystemMessage(AGENT_SYSTEM), *_complete_tool_history(previous), current[0]]
    if turn_context := _turn_context(state):
        messages.append(HumanMessage(turn_context))
    return [*messages, *current[1:]]


def _log_model_context(state: ConversationState, messages: list[AnyMessage]) -> None:
    if context_logger.isEnabledFor(logging.INFO):
        context_logger.info("model_ctx conv=%s step=%s summary=%r window_count=%s tokens=%s window=%r",
                            state.get("conversation_id"), state.get("steps", 0) + 1,
                            state.get("summary", ""), len(messages) - 1, memory.count_tokens(messages),
                            [(msg.type, msg.text[:40]) for msg in messages[1:]])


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


async def main_agent(state: ConversationState) -> dict:
    previous = state.get("tool_calls", [])
    knowledge = state["route"] == "knowledge"
    offered = {action["type"] for action in state.get("suggested_actions", [])}
    if state["route"] == "refund_flow":
        tools = [submit_refund] if state.get("evidence") and "refund_form" not in offered else []
    else:
        disabled = {"submit_refund"}
        if knowledge:
            disabled.add("query_faq")
        if state.get("intent") != "人工" or state.get("trace", {}).get("ticket_reviewed"):
            disabled.add("create_ticket")
        tools = [spec.tool for spec in (await registry.get_all_specs()).values() if spec.name not in disabled]
    model = get_chat_model(streaming=True, rag=knowledge, max_tokens=settings.max_output_tokens)
    if tools:
        model = model.bind_tools(tools)
    usage = _LatestUsage()
    messages = _agent_messages(state)
    _log_model_context(state, messages)
    config = merge_configs(ensure_config(), {"callbacks": [usage]})
    reply: AIMessage = await model.ainvoke(messages, config=config)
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


def _tool_denial(call: ToolCall, state: ConversationState) -> str | None:
    name = call["name"]
    if name == "submit_refund":
        order_id = call["args"].get("order_id")
        if (state["route"] != "refund_flow" or not state.get("evidence")
                or not isinstance(order_id, str) or order_id.strip() != state.get("order_id")):
            return "仅可为当前已查明政策的订单提供表单"
    elif state["route"] == "refund_flow":
        return "退款流程已获取订单与政策，仅可提供退款申请表单"
    elif name == "create_ticket" and state.get("intent") != "人工":
        return "用户明确请求建工单或人工跟进后才可发起"
    elif name == "query_faq" and state["route"] == "knowledge":
        return "本轮已提供编号证据，请使用现有证据"
    return None


async def agent_tools(state: ConversationState) -> dict:
    reply = state["messages"][-1]
    calls = reply.tool_calls
    trace = state.get("trace", {})
    invalid_ids = trace.get("invalid_calls", [])
    ticket = next((call for call in calls if call["name"] == "create_ticket"), None)
    ticket_reviewed = bool(trace.get("ticket_reviewed"))
    confirmed = False
    reviewed_here = False
    if ticket and not ticket_reviewed and ticket["id"] not in invalid_ids and not _tool_denial(ticket, state):
        spec = registry.get_builtin_spec("create_ticket")
        args = ticket["args"]
        if spec and validate_args(spec, args) is None:
            # The node restarts on resume. No tools or audit writes run before the pause.
            decision = interrupt({
                "type": "confirm_ticket",
                "preview": {"ticket_type": args["ticket_type"], "description": args["description"].strip()},
            })
            confirmed = isinstance(decision, dict) and decision.get("confirmed") is True
            reviewed_here = True

    specs = await registry.get_all_specs()
    actions = list(state.get("suggested_actions", []))
    citations = list(state.get("citations", []))
    snapshot = state.get("retrieved_snapshot")
    results = list(state.get("tool_results", []))
    recorded = set(trace.get("faq_low_sources", []))
    messages = []

    for call in calls:
        deny_note = _tool_denial(call, state)
        if call["name"] == "create_ticket" and not deny_note:
            if ticket_reviewed or call is not ticket:
                deny_note = "一次只处理一个建工单请求，请不要再次发起"
            elif reviewed_here and not confirmed:
                deny_note = "用户取消了本次建工单，请不要再发起"
        run = await execute_tool_call(
            call, state["conversation_id"], specs,
            confirmed=confirmed and call is ticket, deny_note=deny_note,
            invalid_args=call["id"] in invalid_ids,
            operation_id=f"{reply.id}:{call['id']}" if call is ticket else None,
        )
        if call["name"] == "submit_refund" and run.ok:
            if not any(item["type"] == "refund_form" for item in actions):
                actions.append(run.result)
            run.tool_message.content = "已提供退款申请表单。请告诉用户可点击填写并提交申请。"
        if run.citations:
            numbered = [{**item, "n": n} for n, item in enumerate(run.citations, len(citations) + 1)]
            citations.extend(numbered)
            run.tool_message.content = format_evidence(numbered)
        source = run.low_confidence_source
        if run.retrieved_snapshot is not None:
            snapshot = run.retrieved_snapshot
        if source and source not in recorded:
            await repository.insert_low_confidence(
                state["conversation_id"], _user_text(state), source, run.low_confidence_reason,
                run.retrieved_snapshot,
            )
            recorded.add(source)
        tool_message = run.tool_message
        if memory.chars_to_tokens(tool_message.text) > settings.tool_result_max_tokens:
            limit = int(settings.tool_result_max_tokens * settings.zh_chars_per_token)
            tool_message = tool_message.model_copy(update={"content": tool_message.text[:limit]})
        messages.append(tool_message)
        results.append({"tool_call_id": run.tool_call_id, "name": run.name,
                        "ok": run.ok, "content": run.tool_message.text})

    update = {"messages": messages, "citations": citations, "suggested_actions": actions,
              "retrieved_snapshot": snapshot,
              "tool_results": results, "trace": {"faq_low_sources": sorted(recorded),
                                                "ticket_reviewed": ticket_reviewed or reviewed_here}}
    if recorded and not citations and not actions and all(result["name"] == "query_faq" for result in results):
        update["trace"]["faq_fallback"] = True
    return update


async def log_node(state: ConversationState) -> dict:
    msg_id = await repository.append_message(state["conversation_id"], "assistant", content=state["answer"])
    logger.info("ch06 turn conv=%s intent=%s route=%s trace=%s", state["conversation_id"], state["intent"],
                state["route"], state.get("trace", {}))
    last = state["messages"][-1]
    return {"messages": [last.model_copy(update={
        "response_metadata": {**last.response_metadata, "db_msg_id": msg_id},
    })]}
