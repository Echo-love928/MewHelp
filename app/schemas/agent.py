from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, StringConstraints

from app.schemas.actions import OrderChoice, RefundFormAction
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


TicketType = Literal["售后", "投诉", "咨询"]
TicketDescription = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]


class TicketDraft(BaseModel):
    ticket_type: TicketType
    description: TicketDescription


class CreateTicketRequest(TicketDraft):
    conversation_id: int = Field(strict=True, gt=0, le=2**63 - 1)


class CreateTicketResponse(BaseModel):
    ticket_no: str
    status: Literal["待处理"]


class TicketConfirmation(BaseModel):
    type: Literal["confirm_ticket"]
    preview: TicketDraft
    interrupt_id: str


class TransferHumanAction(BaseModel):
    type: Literal["transfer_human"]


class CreateTicketAction(BaseModel):
    type: Literal["create_ticket"]
    draft: TicketDraft


SuggestedAction = Annotated[TransferHumanAction | CreateTicketAction | RefundFormAction, Field(discriminator="type")]


class AgentResponse(BaseModel):
    conversation_id: int
    answer: str
    tool_calls: list[ToolCallView]
    tool_results: list[ToolResultView]
    suggested_actions: list[SuggestedAction] = Field(default_factory=list)
    interrupt: list[OrderChoice] | TicketConfirmation | None = None
