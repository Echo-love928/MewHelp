from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage, ToolCall
from langgraph.graph.message import add_messages


def merge_dict(a: dict | None, b: dict | None) -> dict:
    return {**(a or {}), **(b or {})}


class ConversationState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    user_id: str
    conversation_id: int
    summary: str
    summary_upto_msg_id: int
    layer1_from_msg_id: int
    intent: str
    resolved_query: str
    intent_confidence: float
    order_id: str
    order_data: dict
    route: str
    evidence: str
    citations: list[dict]
    evidence_strong: bool
    evidence_confidence: float
    retrieved_snapshot: list[dict] | None
    fallback_source: str | None
    low_confidence_source: str | None
    low_confidence_reason: str | None
    answer: str
    steps: int
    tokens_used: int
    suggested_actions: list[dict]
    tool_calls: list[ToolCall]
    tool_results: list[dict]
    trace: Annotated[dict[str, Any], merge_dict]
