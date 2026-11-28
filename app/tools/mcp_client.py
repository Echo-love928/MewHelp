"""动态发现自建 MCP 工具，并在客服侧格式化业务结果。"""

import asyncio
import logging
from functools import lru_cache

from jsonschema.exceptions import SchemaError
from langchain_mcp_adapters.client import MultiServerMCPClient

from app.config import settings
from app.tools.registry import ToolSpec, check_spec, spec_from_langchain_tool

logger = logging.getLogger(__name__)

_LOGISTICS_STATUSES = {
    "PICKED_UP": "已揽件", "IN_TRANSIT": "运输中", "DELIVERING": "派送中", "DELIVERED": "已签收",
}
_WARRANTY_STATUSES = {"IN_WARRANTY": "在保", "EXPIRED": "已过保"}
_RETURN_STATUSES = {
    "NO_RETURN": "无退货记录", "AWAITING_SHIPMENT": "待寄回", "INSPECTING": "验收中", "REFUNDED": "已退款",
}


def _format_logistics(data: dict) -> dict:
    status = _LOGISTICS_STATUSES.get(data["status_code"], "状态未知")
    city = data["current_city"]
    return {
        "tracking_no": data["tracking_no"],
        "status": status,
        "location": f"{city}收件地" if status in {"派送中", "已签收"} else f"{city}分拨中心",
        "timeline": [*data["trace"], f"当前状态：{status}"],
    }


def _format_warranty(data: dict) -> dict:
    return {"order_id": data["order_id"], "warranty_until": data["warranty_until"],
            "status": _WARRANTY_STATUSES.get(data["warranty_code"], "状态未知")}


def _format_return_status(data: dict) -> dict:
    return {"order_id": data["order_id"], "status": _RETURN_STATUSES.get(data["status_code"], "状态未知")}


_FORMATTERS = {
    ("logistics", "query_logistics"): _format_logistics,
    ("aftersales", "query_warranty"): _format_warranty,
    ("aftersales", "query_return_status"): _format_return_status,
}


@lru_cache(maxsize=1)
def _client(logistics_url: str, aftersales_url: str) -> MultiServerMCPClient:
    return MultiServerMCPClient({
        "logistics": {"transport": "streamable_http", "url": logistics_url},
        "aftersales": {"transport": "streamable_http", "url": aftersales_url},
    }, handle_tool_errors=False)


async def _fetch_server(client: MultiServerMCPClient, server: str) -> list[ToolSpec]:
    try:
        tools = await asyncio.wait_for(client.get_tools(server_name=server), timeout=settings.mcp_tool_timeout)
    except Exception as exc:
        logger.warning("MCP 工具发现失败 server=%s error=%s", server, type(exc).__name__)
        return []

    specs = []
    for tool in tools:
        try:
            spec = spec_from_langchain_tool(
                tool, source="mcp", mcp_server=server, format_result=_FORMATTERS.get((server, tool.name)),
            )
            check_spec(spec)
            specs.append(spec)
        except (SchemaError, ValueError, TypeError) as exc:
            logger.warning("跳过无效 MCP 工具 server=%s name=%s error=%s", server, tool.name, type(exc).__name__)
    return specs


async def fetch_mcp_specs() -> list[ToolSpec]:
    client = _client(settings.mcp_logistics_url, settings.mcp_aftersales_url)
    # 并发发现且逐台降级，每次 get_tools 会新建会话、重新取清单。
    groups = await asyncio.gather(_fetch_server(client, "logistics"), _fetch_server(client, "aftersales"))
    return [spec for group in groups for spec in group]
