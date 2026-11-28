"""本地工具定义与每轮发现的 MCP 工具使用同一种规格。"""

import importlib
import logging
import pkgutil
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from typing import Any, Literal

from jsonschema import Draft202012Validator
from langchain_core.tools import BaseTool

logger = logging.getLogger(__name__)

# 接入的是自建查询服务。权限由本地清单决定，接入不受信服务时需先限定其可用工具。
WRITE_TOOLS = frozenset({"create_ticket"})


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    json_schema: dict
    tool: BaseTool
    permission: Literal["read", "write"]
    source: Literal["builtin", "mcp"]
    mcp_server: str | None = None
    timeout: float | None = None
    inject_conversation: bool = False
    format_result: Callable[[Any], Any] | None = None


_builtins: dict[str, ToolSpec] = {}


def permission_for(name: str) -> Literal["read", "write"]:
    return "write" if name in WRITE_TOOLS else "read"


def spec_from_langchain_tool(
    tool: BaseTool,
    *,
    source: Literal["builtin", "mcp"],
    mcp_server: str | None = None,
    timeout: float | None = None,
    inject_conversation: bool = False,
    format_result: Callable[[Any], Any] | None = None,
) -> ToolSpec:
    # LangChain's public tool schema excludes system-injected arguments.
    schema = tool.tool_call_schema
    if not isinstance(schema, dict):
        schema = schema.model_json_schema()
    if inject_conversation:
        schema = {**schema, "additionalProperties": False}
    return ToolSpec(tool.name, tool.description, schema, tool, permission_for(tool.name),
                    source, mcp_server, timeout, inject_conversation, format_result)


def check_spec(spec: ToolSpec) -> None:
    if not spec.name.strip() or not spec.description.strip() or spec.json_schema.get("type") != "object":
        raise ValueError("工具需要名称、描述和对象参数定义")
    Draft202012Validator.check_schema(spec.json_schema)


def register(spec: ToolSpec) -> None:
    if spec.name in _builtins:
        logger.warning("跳过重名工具 %s", spec.name)
        return
    check_spec(spec)
    _builtins[spec.name] = spec


@cache
def _scan_builtins() -> None:
    from app.tools import builtin

    for module in pkgutil.walk_packages(builtin.__path__, prefix=f"{builtin.__name__}."):
        importlib.import_module(module.name)


def builtin_specs() -> list[ToolSpec]:
    _scan_builtins()
    return list(_builtins.values())


def get_builtin_spec(name: str) -> ToolSpec | None:
    _scan_builtins()
    return _builtins.get(name)


async def get_all_specs() -> dict[str, ToolSpec]:
    from app.tools.mcp_client import fetch_mcp_specs

    specs = {spec.name: spec for spec in builtin_specs()}
    for spec in await fetch_mcp_specs():
        if spec.name in specs:
            logger.warning("跳过重名工具 %s（来源 %s）", spec.name, spec.mcp_server)
        else:
            specs[spec.name] = spec
    return specs
