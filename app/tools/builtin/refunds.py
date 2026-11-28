from langchain_core.tools import tool

from app.schemas.actions import OrderId
from app.tools import registry


@tool
async def submit_refund(order_id: OrderId) -> dict:
    """政策及订单条件支持申请退款时，为当前订单提议显示退款表单。此调用不创建工单。"""
    return {"type": "refund_form", "draft": {"order_id": order_id}}


registry.register(registry.spec_from_langchain_tool(submit_refund, source="builtin"))
