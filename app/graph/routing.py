import re

from langchain_core.messages import AIMessage

from app.config import settings
from app.graph.state import ConversationState

INTENT_TO_ROUTE = {
    "商品咨询": "knowledge",
    "退款退货": "refund_flow",
    "物流": "business",
    "订单": "business",
    "售后": "refund_flow",
    "投诉": "escalate",
    "人工": "business",
    "闲聊": "fallback_script",
    "其他": "fallback_script",
}
_CURRENT_OFFERS = re.compile(r"(?:最近|现在|当前|今天|目前|近期).{0,16}(?:优惠|折扣|促销|满减)|(?:有什么|有哪些).{0,8}(?:优惠|折扣|促销)")


def route_by_intent(state: ConversationState) -> str:
    intent = state.get("intent", "")
    query = state.get("resolved_query", "")
    if intent == "商品咨询" and _CURRENT_OFFERS.search(query):
        if not any(term in query for term in ("政策", "规则", "怎么用", "如何使用")):
            return "business"
    return INTENT_TO_ROUTE.get(intent, "business")


def confidence_gate(state: ConversationState) -> str:
    return "strong" if state.get("evidence_strong") else "weak"


def should_continue(state: ConversationState) -> str:
    if state.get("answer"):
        return "stop"
    last = (state.get("messages") or [None])[-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "fallback" if state.get("steps", 0) >= settings.max_agent_steps else "continue"
    return "stop"
