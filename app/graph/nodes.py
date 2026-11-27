import asyncio
import json
import logging
import re
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolCall, ToolMessage
from langchain_core.messages.ai import UsageMetadata
from langchain_core.outputs import ChatGenerationChunk
from langgraph.types import Overwrite, interrupt
from pydantic import ValidationError

from app.config import settings
from app.core import coref, intent, query_understanding, retrieval
from app.core.llm import get_chat_model
from app.core.memory import trim_history
from app.core.prompts import (
    AGENT_SYSTEM, CHITCHAT_REPLY, COMPLAINT_REPLY, FALLBACK_REPLY, OTHER_REPLY,
    REFUND_JUDGE_HINT, STEP_LIMIT_REPLY,
)
from app.core.rag import assess_evidence, citations_for, format_evidence
from app.db import repository
from app.graph.routing import confidence_gate, route_by_intent
from app.graph.state import ConversationState
from app.schemas.actions import RefundDraft
from app.schemas.agent import TicketDraft
from app.tools import business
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


def _recent_history(previous: list[AnyMessage]) -> list[AnyMessage]:
    return trim_history(_visible_history(previous)[-8:], settings.token_budget // 2)


async def resolve_reference(state: ConversationState) -> dict:
    previous, current = _split_turn(state)
    query = current[0].text
    resolved = await coref.resolve(query, _recent_history(previous))
    return {"resolved_query": resolved,
            "trace": Overwrite({"coref": "passthrough" if resolved == query else "rewritten",
                                "resolved_query": resolved})}


async def classify_intent(state: ConversationState) -> dict:
    previous, current = _split_turn(state)
    context = "\n".join(f"{msg.type}: {msg.text}" for msg in _recent_history(previous))
    result = await intent.classify(state.get("resolved_query") or current[0].text, context=context)
    label, confidence = result["intent"], result["confidence"]
    route = route_by_intent({"intent": label})
    classification = {"intent": label, "intent_confidence": confidence, "route": route}
    return {**classification, "trace": classification}


async def retrieve_knowledge(state: ConversationState) -> dict:
    query = state.get("resolved_query") or _user_text(state)
    hits = await retrieval.search_knowledge(query)
    source, reason = await assess_evidence(query, hits)
    trace = {"forced_rag": True, "evidence_top": hits[0].get("rerank_score", 0.0) if hits else 0.0}
    if source:
        return {"evidence_strong": False, "low_confidence_source": source,
                "low_confidence_reason": reason, "trace": trace}
    citations = citations_for(hits)
    return {"evidence_strong": True, "evidence": format_evidence(citations), "citations": citations, "trace": trace}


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
        previous, current = _split_turn(state)
        explicit = _order_ids(current[0].text)
        if explicit:
            candidates = explicit
        else:
            known = {order_id for msg in _recent_history(previous) for order_id in _order_ids(msg.text)}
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
    if source := state.get("low_confidence_source"):
        await repository.insert_low_confidence(
            state["conversation_id"], _user_text(state), source, state.get("low_confidence_reason"),
        )
    text = STEP_LIMIT_REPLY if state.get("trace", {}).get("stop") == "step_limit" else FALLBACK_REPLY
    return {**_reply(text), "trace": {"fallback": True}}


def _agent_messages(state: ConversationState) -> list[AnyMessage]:
    previous, current = _split_turn(state)
    system = AGENT_SYSTEM
    if state["route"] == "refund_flow":
        order_data = json.dumps(state["order_data"], ensure_ascii=False)
        evidence = state.get("evidence") or "无可用政策证据"
        system = f"{REFUND_JUDGE_HINT}\n\n订单数据：{order_data}\n\n政策证据：\n{evidence}"
    elif evidence := state.get("evidence"):
        system += "\n\n本轮已完成知识检索。请使用以下编号证据，勿再调用 query_faq。可按需查业务数据。\n" + evidence
    question = [HumanMessage(state.get("resolved_query") or current[0].text)]
    history = trim_history(_visible_history(previous) + question, settings.token_budget)
    return [SystemMessage(system), *(history or question), *current[1:]]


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
        tools = [business.submit_refund] if state.get("evidence") and "refund_form" not in offered else []
    else:
        disabled = {"submit_refund"}
        if knowledge:
            disabled.add("query_faq")
        if "create_ticket" in offered:
            disabled.add("create_ticket")
        tools = [tool for tool in get_all_tools() if tool.name not in disabled]
    model = get_chat_model(streaming=True, rag=knowledge)
    if tools:
        model = model.bind_tools(tools)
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
    if state["route"] == "refund_flow":
        return tool_error(call_id, name, "退款流程已获取订单与政策，仅可提供退款申请表单")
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
    business_calls = [call for call in calls if call["name"] not in {"create_ticket", "submit_refund"}]
    runs = iter(await asyncio.gather(*(_run_tool(call, state) for call in business_calls)))

    for call in calls:
        if call["name"] == "submit_refund":
            try:
                draft = RefundDraft.model_validate(call["args"])
            except ValidationError:
                run = tool_error(call["id"], call["name"], "请提供有效的订单号")
            else:
                if (state["route"] != "refund_flow" or not state.get("evidence")
                        or draft.order_id != state.get("order_id")):
                    run = tool_error(call["id"], call["name"], "仅可为当前已查明政策的订单提供表单")
                else:
                    if not any(item["type"] == "refund_form" for item in actions):
                        actions.append({"type": "refund_form", "draft": draft.model_dump()})
                    suggestion = ToolMessage(
                        "已提供退款申请表单。请告诉用户可点击填写并提交申请。",
                        tool_call_id=call["id"], name=call["name"],
                    )
                    run = ToolRun(call["id"], call["name"], True, suggestion)
        elif call["name"] == "create_ticket" and state["route"] == "refund_flow":
            run = tool_error(call["id"], call["name"], "退款流程仅可提供退款申请表单")
        elif call["name"] == "create_ticket":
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
    logger.info("ch06 turn conv=%s intent=%s route=%s trace=%s", state["conversation_id"], state["intent"],
                state["route"], state.get("trace", {}))
    return {}
