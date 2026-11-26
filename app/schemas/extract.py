from enum import Enum

from pydantic import BaseModel, Field


class ExtractRequest(BaseModel):
    text: str = Field(min_length=1, description="用户的售后描述原文")


class RequestType(str, Enum):
    REFUND = "退款"
    EXCHANGE = "换货"
    REPAIR = "维修"
    COMPLAINT = "投诉"
    OTHER = "其他"


class AfterSalesTicket(BaseModel):
    """从用户售后描述中提取的结构化工单。"""

    order_id: str | None = Field(default=None, description="原文中的订单号，缺失时为 null")
    request_type: RequestType = Field(description="用户的主要诉求类型")
    expected_solution: str = Field(min_length=1, description="用一句话概括用户期望的处理方案")
