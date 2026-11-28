from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, model_validator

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
    order_id: OrderId | None = None
    confirmed: bool | None = Field(default=None, strict=True)
    interrupt_id: str | None = Field(default=None, min_length=1, max_length=128)
    user_id: ActionUserId | None = None

    @model_validator(mode="after")
    def check_action(self) -> "ResumeRequest":
        if (self.order_id is None) == (self.confirmed is None):
            raise ValueError("请提交订单号或工单确认结果，两者只能选一项")
        return self


class OrderChoice(BaseModel):
    order_id: OrderId
    product: str
    status: str
    amount: int
