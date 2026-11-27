from typing import Any

from pydantic import BaseModel

from app.schemas.chat import ChatRequest


class AgentRequest(ChatRequest):
    pass


class ToolCallView(BaseModel):
    id: str
    name: str
    args: dict[str, Any]


class ToolResultView(BaseModel):
    tool_call_id: str
    name: str
    ok: bool
    content: str


class AgentResponse(BaseModel):
    conversation_id: int
    answer: str
    tool_calls: list[ToolCallView]
    tool_results: list[ToolResultView]
