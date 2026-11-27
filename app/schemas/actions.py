from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

OrderId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]
ConversationId = Annotated[int, Field(strict=True, gt=0, le=2**63 - 1)]
ActionUserId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]
RefundReason = Literal["七天无理由", "质量问题", "发错货", "不想要了", "其他"]


class RefundDraft(BaseModel):
    order_id: OrderId


class RefundFormAction(BaseModel):
    type: Literal["refund_form"]
    draft: RefundDraft


class CreateRefundRequest(RefundDraft):
    conversation_id: ConversationId
    user_id: ActionUserId | None = None
    reason: RefundReason


class CreateRefundResponse(BaseModel):
    ticket_no: str
    status: Literal["退款申请已提交"] = "退款申请已提交"


class ResumeRequest(BaseModel):
    conversation_id: ConversationId
    order_id: OrderId
    user_id: ActionUserId | None = None


class OrderChoice(BaseModel):
    order_id: OrderId
    product: str
    status: str
    amount: int
