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
    "闲聊": "fallback_script",
    "其他": "fallback_script",
}


def route_by_intent(state: ConversationState) -> str:
    return INTENT_TO_ROUTE.get(state.get("intent", ""), "business")


def confidence_gate(state: ConversationState) -> str:
    return "strong" if state.get("evidence_strong") else "weak"


def should_continue(state: ConversationState) -> str:
    if state.get("answer"):
        return "stop"
    last = (state.get("messages") or [None])[-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "fallback" if state.get("steps", 0) >= settings.max_agent_steps else "continue"
    return "stop"
