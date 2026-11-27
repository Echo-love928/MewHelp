import asyncio
import json
import logging
from dataclasses import dataclass, field

from langchain_core.messages import ToolCall, ToolMessage
from pydantic import ValidationError

from app.tools import registry

logger = logging.getLogger(__name__)


@dataclass
class ToolRun:
    tool_call_id: str
    name: str
    ok: bool
    tool_message: ToolMessage
    citations: list[dict] = field(default_factory=list)
    low_confidence_source: str | None = None
    low_confidence_reason: str | None = None


def tool_error(call_id: str, name: str, message: str) -> ToolRun:
    return ToolRun(call_id, name, False, ToolMessage(
        content=f"工具执行失败：{message}", tool_call_id=call_id, name=name, status="error"
    ))


async def execute_tool_call(
    tool_call: ToolCall, conversation_id: int, timeout: float = 5.0, max_retries: int = 2
) -> ToolRun:
    name, call_id = tool_call["name"], tool_call["id"]
    tool = registry.get_tool(name)
    if tool is None:
        return tool_error(call_id, name, "未知工具")

    args = dict(tool_call["args"])
    if name in registry.INJECT_CONVERSATION:
        args["conversation_id"] = conversation_id

    retries = 0 if name in registry.NO_RETRY else max_retries
    for attempt in range(retries + 1):
        try:
            result = await asyncio.wait_for(tool.ainvoke(args), timeout=timeout)
            citations = result.pop("citations", []) if name == "query_faq" else []
            if citations:
                result.pop("evidence", None)
            source = result.get("source") if name == "query_faq" and result.get("sufficient") is False else None
            content = json.dumps(result, ensure_ascii=False)
            return ToolRun(call_id, name, True, ToolMessage(
                content=content, tool_call_id=call_id, name=name
            ), citations, source, result.get("reason") if source else None)
        except ValidationError:
            return tool_error(call_id, name, "参数校验失败")
        except Exception as exc:
            if attempt == retries:
                logger.warning("工具执行失败 name=%s error=%s", name, type(exc).__name__)
                return tool_error(call_id, name, "执行超时" if isinstance(exc, TimeoutError) else "工具暂时不可用")
            await asyncio.sleep(0.2 * (attempt + 1))
    raise AssertionError("Tool execution did not run")
