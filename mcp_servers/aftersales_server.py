"""运行方式：python -m mcp_servers.aftersales_server"""

import os
from random import Random
from typing import Annotated, Any

from mcp.server.fastmcp import FastMCP
from pydantic import Field

mcp = FastMCP(
    "aftersales", host="127.0.0.1", port=int(os.environ.get("PORT", "8102")),
    stateless_http=True, json_response=True,
)
OrderId = Annotated[str, Field(min_length=1, max_length=64, description="订单号，例如 1001")]


@mcp.tool()
def query_warranty(order_id: OrderId) -> dict[str, Any]:
    """查询某笔订单商品的在保状态和保修到期日。"""
    rng = Random(f"warranty:{order_id}")
    code = rng.choice(("IN_WARRANTY", "EXPIRED"))
    year = 2027 if code == "IN_WARRANTY" else 2025
    return {
        "order_id": order_id, "warranty_code": code,
        "warranty_until": f"{year}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
        "policy_ref": "AS-POLICY-07",
    }


@mcp.tool()
def query_return_status(order_id: OrderId) -> dict[str, str]:
    """查询某笔订单的退货申请进度。可以查到待寄回、验收中、已退款或无记录。"""
    rng = Random(f"return:{order_id}")
    return {"order_id": order_id, "status_code": rng.choice((
        "NO_RETURN", "AWAITING_SHIPMENT", "INSPECTING", "REFUNDED",
    ))}


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
