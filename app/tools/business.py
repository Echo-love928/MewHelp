from random import Random
from typing import Annotated

from langchain_core.tools import InjectedToolArg, tool
from pydantic import StringConstraints

from app.core import retrieval
from app.core.rag import assess_evidence, citations_for, format_evidence
from app.db import repository
from app.schemas.actions import OrderId
from app.schemas.agent import TicketDescription, TicketType

TrackingNo = Annotated[str, StringConstraints(strip_whitespace=True, min_length=8, max_length=64)]
Keyword = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)]


def _logistics_state(tracking_no: str) -> tuple[str, str]:
    rng = Random(f"logistics:{tracking_no}")
    return rng.choice(["已揽件", "运输中", "派送中", "已签收"]), rng.choice(["深圳", "广州", "杭州", "上海", "成都"])


def order_snapshot(order_id: str) -> dict:
    """与订单选择器共用的稳定演示数据。"""
    rng = Random(f"order:{order_id}")
    status = rng.choice(["待付款", "已付款", "已发货", "已签收"])
    tracking_no = None
    if order_id == "1001" or status in {"已发货", "已签收"}:
        tracking_no = f"SF{Random(f'tracking:{order_id}').randrange(10**12):012d}"
        shipping_status, _ = _logistics_state(tracking_no)
        status = "已签收" if shipping_status == "已签收" else "已发货"
    return {
        "order_id": order_id,
        "status": status,
        "amount": rng.randint(50, 2000),
        "created_at": f"2026-07-{rng.randint(1, 12):02d} 10:00",
        "product": rng.choice(["智能猫砂盆", "猫粮 5kg", "猫爬架", "自动饮水机"]),
        "tracking_no": tracking_no,
    }


def list_user_orders(user_id: str) -> list[dict]:
    rng = Random(f"user_orders:{user_id}")
    order_ids = rng.sample(range(1000, 10000), rng.randint(2, 4))
    fields = ("order_id", "product", "status", "amount")
    orders = (order_snapshot(str(order_id)) for order_id in order_ids)
    return [{key: order[key] for key in fields} for order in orders]


@tool
async def query_order(order_id: OrderId) -> dict:
    """查订单状态、金额、商品和快递单号。演示也接受四位手机号尾号作为查询键，例如 1001。"""
    return order_snapshot(order_id)


@tool
async def submit_refund(order_id: OrderId) -> dict:
    """政策及订单条件支持申请退款时，为当前订单提议显示退款表单。此调用不创建工单。"""
    return {"type": "refund_form", "draft": {"order_id": order_id}}


@tool
async def query_product(product_name: Keyword) -> dict:
    """按商品名称或关键词查商品的价格、库存和规格。"""
    rng = Random(f"product:{product_name}")
    return {
        "product_name": product_name,
        "price": rng.randint(20, 999),
        "stock": rng.randint(0, 500),
        "spec": rng.choice(["标准装", "家庭装", "试用装"]),
    }


@tool
async def query_logistics(tracking_no: TrackingNo) -> dict:
    """按快递单号查物流。使用用户提供或 query_order 返回的 tracking_no。"""
    status, city = _logistics_state(tracking_no)
    return {
        "tracking_no": tracking_no,
        "status": status,
        "location": f"{city}收件地" if status in {"派送中", "已签收"} else f"{city}分拨中心",
        "timeline": [f"{city}分拨中心 已发出", f"当前状态：{status}"],
    }


@tool
async def query_faq(keyword: Keyword, category: Keyword | None = None) -> dict:
    """查平台政策、公开型号规格和操作流程。keyword 保留用户原话的型号、条件和全部子问题。category 仅在已知知识库精确分类值时提供。"""
    rows = await retrieval.search_knowledge(keyword, category=category)
    source, reason = await assess_evidence(keyword, rows)
    if source:
        return {"sufficient": False, "source": source, "reason": reason, "citations": [],
                "message": "证据不足，请明确说明无法确认"}
    citations = citations_for(rows)
    return {"sufficient": True, "citations": citations, "evidence": format_evidence(citations),
            "message": "证据充足，请据编号证据回答"}


@tool
async def create_ticket(
    description: TicketDescription,
    ticket_type: TicketType,
    conversation_id: Annotated[int, InjectedToolArg],
) -> dict:
    """提议用户创建工单。description 概括用户问题，ticket_type 选择售后、投诉或咨询。"""
    ticket_no = await repository.create_ticket(conversation_id, description, ticket_type)
    return {"ticket_no": ticket_no, "status": "待处理"}
