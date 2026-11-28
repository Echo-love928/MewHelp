"""运行方式：python -m mcp_servers.logistics_server"""

import asyncio
import os
from typing import Annotated, Any

from mcp.server.fastmcp import FastMCP
from pydantic import Field

from mcp_servers.mock_logistics import logistics_state

mcp = FastMCP(
    "logistics", host="127.0.0.1", port=int(os.environ.get("PORT", "8101")),
    stateless_http=True, json_response=True,
)
_DELAY = float(os.environ.get("MOCK_DELAY_SECONDS", "0"))


@mcp.tool()
async def query_logistics(
    tracking_no: Annotated[str, Field(min_length=8, max_length=64, description="物流单号，例如 SF123456789012")],
) -> dict[str, Any]:
    """按快递单号查询物流状态、当前位置和轨迹。接受用户给出的单号或 query_order 返回的 tracking_no。"""
    if _DELAY > 0:
        await asyncio.sleep(_DELAY)
    code, city = logistics_state(tracking_no)
    return {
        "tracking_no": tracking_no,
        "status_code": code,
        "current_city": city,
        "trace": [f"{city}分拨中心 已发出"],
        "carrier_code": "SF-EXP-01",
    }


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
