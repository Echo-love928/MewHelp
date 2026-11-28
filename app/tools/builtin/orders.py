from random import Random
from typing import Annotated

from langchain_core.tools import tool
from pydantic import StringConstraints

from app.schemas.actions import OrderId
from app.tools import business, registry


@tool
async def query_order(order_id: OrderId) -> dict:
    """查订单状态、金额、商品和快递单号。查物流时把返回的 tracking_no 传给 query_logistics。演示也接受四位手机号尾号，例如 1001。"""
    return business.order_snapshot(order_id)


@tool
async def query_product(product_name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)]) -> dict:
    """按商品名称或关键词查商品的价格、库存和规格。"""
    rng = Random(f"product:{product_name}")
    return {
        "product_name": product_name,
        "price": rng.randint(20, 999),
        "stock": rng.randint(0, 500),
        "spec": rng.choice(["标准装", "家庭装", "试用装"]),
    }


registry.register(registry.spec_from_langchain_tool(query_order, source="builtin"))
registry.register(registry.spec_from_langchain_tool(query_product, source="builtin"))
