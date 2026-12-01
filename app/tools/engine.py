"""工具校验、权限、执行和审计。"""

import asyncio
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import httpx
from jsonschema import Draft202012Validator
from langchain_core.messages import ToolCall, ToolMessage
from langchain_core.tools import ToolException
from pydantic import ValidationError

from app.config import settings
from app.db import repository
from app.tools.registry import ToolSpec, permission_for

logger = logging.getLogger(__name__)
_TIMEOUT_ERRORS = (TimeoutError, httpx.TimeoutException)
_TRANSIENT_ERRORS = (*_TIMEOUT_ERRORS, ConnectionError, httpx.TransportError)


@dataclass
class ToolRun:
    tool_call_id: str
    name: str
    tool_message: ToolMessage
    status: str
    retry_count: int
    duration_ms: int
    result: Any = None
    citations: list[dict] = field(default_factory=list)
    low_confidence_source: str | None = None
    low_confidence_reason: str | None = None
    retrieved_snapshot: list[dict] | None = None

    @property
    def ok(self) -> bool:
        return self.status == "成功"


def validate_args(spec: ToolSpec, args: dict) -> str | None:
    # Use schema error messages without echoing an entire argument object.
    error = next(Draft202012Validator(spec.json_schema).iter_errors(args), None)
    if error is None:
        return None
    path = ".".join(map(str, error.absolute_path))
    if error.validator == "required":
        missing = [key for key in error.validator_value if key not in error.instance]
        return f"缺少必填参数 {', '.join(missing)}"
    if error.validator == "additionalProperties":
        return "包含未声明的参数"
    return f"{path or '参数'} 不符合约束 {error.validator}，要求 {error.validator_value}"


def _matches_error(exc: BaseException, types: tuple[type[Exception], ...]) -> bool:
    # The MCP HTTP transport can wrap failures in an AnyIO task group.
    if isinstance(exc, BaseExceptionGroup):
        return all(_matches_error(child, types) for child in exc.exceptions)
    return isinstance(exc, types)


async def _invoke(spec: ToolSpec, args: dict, call_id: str, operation_id: str) -> Any:
    if spec.source == "builtin":
        return await spec.tool.ainvoke(args, config={"configurable": {"tool_operation_id": operation_id}})

    message = await spec.tool.ainvoke(ToolCall(name=spec.name, args=args, id=call_id, type="tool_call"))
    if isinstance(message, ToolMessage):
        if message.status == "error":
            raise ToolException(message.text)
        artifact = message.artifact
        if isinstance(artifact, dict) and "structured_content" in artifact:
            return artifact["structured_content"]
        if message.text.lstrip().startswith(("{", "[")):
            try:
                return json.loads(message.text)
            except json.JSONDecodeError:
                pass
        return message.text or message.content
    return message


async def execute_tool_call(
    tool_call: ToolCall,
    conversation_id: int | None,
    specs: Mapping[str, ToolSpec],
    *,
    confirmed: bool = False,
    deny_note: str | None = None,
    invalid_args: bool = False,
    operation_id: str | None = None,
) -> ToolRun:
    name, call_id = tool_call["name"], tool_call["id"] or ""
    args = tool_call["args"]
    spec = specs.get(name)
    start = perf_counter()
    retry_count = 0
    status = "失败"
    error = None
    content = ""
    result = None
    citations = []
    low_source = low_reason = None
    snapshot = None
    try:
        is_write = spec is not None and (spec.permission == "write" or permission_for(name) == "write")
        if spec is None:
            error = "未知工具"
        elif issue := ("参数不是有效的 JSON 对象" if invalid_args else validate_args(spec, args)):
            status = "校验拦下"
            error = f"参数校验未通过：{issue}。请修正参数或向用户追问。"
        elif deny_note or (is_write and confirmed is not True):
            status = "权限拒绝"
            error = deny_note or "写操作需要用户确认"
        else:
            timeout = spec.timeout
            if timeout is None:
                timeout = settings.mcp_tool_timeout if spec.source == "mcp" else settings.tool_default_timeout
            retries = 0 if is_write else settings.tool_max_retries
            invoke_args = {**args, "conversation_id": conversation_id} if spec.inject_conversation else args
            while True:
                try:
                    result = await asyncio.wait_for(_invoke(spec, invoke_args, call_id, operation_id or call_id), timeout)
                    break
                except Exception as exc:
                    if retry_count >= retries or not _matches_error(exc, _TRANSIENT_ERRORS):
                        raise
                    await asyncio.sleep(0.2 * 2 ** min(retry_count, 3))
                    retry_count += 1

            if spec.format_result:
                result = spec.format_result(result)
            if name == "query_faq" and isinstance(result, dict):
                result = dict(result)
                citations = result.pop("citations", [])
                snapshot = result.pop("retrieved_snapshot", None)
                if citations:
                    result.pop("evidence", None)
                if result.get("sufficient") is False:
                    low_source, low_reason = result.get("source"), result.get("reason")
            content = json.dumps(result, ensure_ascii=False)
            status = "成功"
    except ValidationError:
        status = "校验拦下"
        error = "参数校验未通过，请修正参数或向用户追问。"
    except asyncio.CancelledError:
        error = "工具调用已中断"
        raise
    except Exception as exc:
        if _matches_error(exc, _TIMEOUT_ERRORS):
            status = "超时"
            error = "工具执行超时"
        else:
            error = f"工具暂时不可用：{type(exc).__name__}"
        logger.warning("工具执行失败 name=%s error=%s", name, type(exc).__name__)
    finally:
        duration_ms = int((perf_counter() - start) * 1000)
        try:
            await repository.insert_tool_audit(
                conversation_id=conversation_id, tool_call_id=call_id[:64] or None, tool_name=name[:128],
                tool_source=spec.source if spec else "builtin", mcp_server=spec.mcp_server if spec else None,
                arguments=args, result_summary=content[:500] if status == "成功" else None,
                status=status, error_message=error[:512] if error else None,
                retry_count=retry_count, duration_ms=duration_ms,
            )
        except Exception:
            logger.warning("工具审计写入失败 name=%s call_id=%s", name, call_id, exc_info=True)

    return ToolRun(
        call_id, name,
        ToolMessage(content=error or content, name=name, tool_call_id=call_id,
                    status="success" if status == "成功" else "error"),
        status, retry_count, duration_ms, result, citations, low_source, low_reason, snapshot,
    )
