from random import Random
from typing import Annotated, Literal

from langchain_core.tools import InjectedToolArg, tool
from pydantic import StringConstraints

from app.core import retrieval
from app.core.rag import assess_evidence, citations_for, format_evidence
from app.db import repository

OrderId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]
Keyword = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)]
Description = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]


@tool
async def query_order(order_id: OrderId) -> dict:
    """按订单号查订单状态、金额、下单时间和商品名。订单号示例：1001。"""
    rng = Random(f"order:{order_id}")
    return {
        "order_id": order_id,
        "status": rng.choice(["待付款", "已付款", "已发货", "已签收"]),
        "amount": rng.randint(50, 2000),
        "created_at": f"2026-07-{rng.randint(1, 12):02d} 10:00",
        "product": rng.choice(["智能猫砂盆", "猫粮 5kg", "猫爬架", "自动饮水机"]),
    }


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
async def query_logistics(order_id: OrderId) -> dict:
    """按订单号查物流状态、当前位置和快递轨迹。订单号示例：1001。"""
    rng = Random(f"logistics:{order_id}")
    status = rng.choice(["已揽件", "运输中", "派送中", "已签收"])
    city = rng.choice(["深圳", "广州", "杭州", "上海", "成都"])
    return {
        "order_id": order_id,
        "status": status,
        "location": f"{city}分拨中心",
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
    description: Description,
    ticket_type: Literal["售后", "投诉", "咨询"],
    conversation_id: Annotated[int, InjectedToolArg],
) -> dict:
    """需要人工介入时登记工单。description 概括用户问题，ticket_type 选择售后、投诉或咨询。"""
    ticket_no = await repository.create_ticket(conversation_id, description, ticket_type)
    return {"ticket_no": ticket_no, "status": "已转人工"}
