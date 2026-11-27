from langchain_core.messages import AIMessage

from app.config import settings
from app.graph.state import ConversationState

INTENT_ROUTES = {
    "商品咨询": "knowledge",
    "退款退货": "knowledge",
    "物流": "business",
    "订单": "business",
    "售后": "business",
    "投诉": "complaint",
    "闲聊": "chitchat",
}


def route_by_intent(state: ConversationState) -> str:
    return INTENT_ROUTES.get(state.get("intent", ""), "business")


def confidence_gate(state: ConversationState) -> str:
    return "strong" if state.get("evidence_strong") else "weak"


def should_continue(state: ConversationState) -> str:
    if state.get("answer"):
        return "stop"
    last = (state.get("messages") or [None])[-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "fallback" if state.get("steps", 0) >= settings.max_agent_steps else "continue"
    return "stop"
