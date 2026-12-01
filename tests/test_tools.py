import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool

from app.config import settings
from app.db import repository
from app.tools import engine, registry
from app.tools.builtin.orders import query_order, query_product
from app.tools.engine import execute_tool_call


@pytest.fixture
def audit(monkeypatch):
    recorder = AsyncMock()
    monkeypatch.setattr(repository, "insert_tool_audit", recorder)
    return recorder


def call(name="query_order", **args):
    return {"name": name, "id": "c1", "args": args}


@pytest.mark.parametrize(("tool", "args", "fields"), [
    (query_order, {"order_id": "1001"}, {"status", "amount", "created_at", "product", "tracking_no"}),
    (query_product, {"product_name": "猫粮"}, {"price", "stock", "spec"}),
])
async def test_mock_tools_return_repeatable_results(tool, args, fields):
    data = await tool.ainvoke(args)
    assert data == await tool.ainvoke(args)
    assert fields <= data.keys()


def test_registry_scans_and_hides_injected_arguments(caplog):
    specs = {spec.name: spec for spec in registry.builtin_specs()}
    assert set(specs) == {"query_order", "query_product", "query_faq", "create_ticket", "submit_refund"}
    assert all(spec.name and spec.description and "properties" in spec.json_schema for spec in specs.values())
    ticket = specs["create_ticket"]
    assert ticket.inject_conversation and ticket.permission == "write"
    assert all(spec.permission == "read" for spec in specs.values() if spec is not ticket)
    assert registry.permission_for("mcp_random_tool") == "read"
    assert set(ticket.json_schema["properties"]) == {"description", "ticket_type"}
    assert set(convert_to_openai_tool(ticket.tool)["function"]["parameters"]["properties"]) == {
        "description", "ticket_type",
    }
    registry.register(replace(ticket, description="重名"))
    assert "跳过重名工具" in caplog.text
    assert registry.get_builtin_spec("create_ticket") is ticket


@pytest.mark.parametrize(("name", "args", "attempts"), [
    ("query_order", {"order_id": "1001"}, 2),
    ("create_ticket", {"description": "猫砂盆破损", "ticket_type": "售后"}, 1),
])
async def test_timeout_retries_reads_only(name, args, attempts, monkeypatch, audit):
    async def slow(*_, **__):
        await asyncio.sleep(1)

    invoke = AsyncMock(side_effect=slow)
    spec = replace(registry.get_builtin_spec(name), tool=type("SlowTool", (), {"ainvoke": invoke})(), timeout=0.01)
    monkeypatch.setattr(settings, "tool_max_retries", 1)
    # The scheduler and the audit's high-resolution clock have different precision on Windows.
    clock = iter((1.0, 1.125))
    monkeypatch.setattr(engine, "perf_counter", lambda: next(clock))
    result = await execute_tool_call(call(name, **args), 12, {name: spec}, confirmed=True)
    assert result.status == "超时"
    assert result.tool_message.status == "error" and "超时" in result.tool_message.text
    assert invoke.await_count == attempts
    audit.assert_awaited_once()
    assert audit.call_args.kwargs["retry_count"] == attempts - 1
    assert audit.call_args.kwargs["duration_ms"] == 125


async def test_transient_read_error_recovers_and_preserves_empty_result(audit):
    invoke = AsyncMock(side_effect=[ConnectionError(), {"sufficient": False}])
    spec = replace(registry.get_builtin_spec("query_order"), tool=type("FlakyTool", (), {"ainvoke": invoke})())
    result = await execute_tool_call(call(order_id="1001"), 12, {spec.name: spec})
    assert result.ok and result.result == {"sufficient": False}
    assert invoke.await_count == 2 and result.retry_count == 1


async def test_permanent_tool_failure_is_not_retried_and_audit_failure_is_isolated(audit):
    audit.side_effect = RuntimeError("database unavailable")
    invoke = AsyncMock(side_effect=RuntimeError("tool error"))
    spec = replace(registry.get_builtin_spec("query_order"), tool=type("FailingTool", (), {"ainvoke": invoke})())
    result = await execute_tool_call(call(order_id="1001"), 12, {spec.name: spec})
    assert not result.ok and result.retry_count == 0 and "RuntimeError" in result.tool_message.text
    invoke.assert_awaited_once()
    real = registry.get_builtin_spec("query_order")
    assert (await execute_tool_call(call(order_id="1001"), 12, {real.name: real})).ok


@pytest.mark.parametrize("args", [{}, {"order_id": 123}, {"order_id": "x" * 65}])
async def test_schema_rejects_invalid_arguments(args, audit):
    spec = registry.get_builtin_spec("query_order")
    result = await execute_tool_call(call(**args), 12, {spec.name: spec})
    assert result.status == "校验拦下" and result.retry_count == 0
    assert "请修正参数或向用户追问" in result.tool_message.text
    assert audit.call_args.kwargs["arguments"] == args


async def test_unknown_tool_returns_matching_error_message(audit):
    result = await execute_tool_call(call("not_a_tool"), None, {})
    assert not result.ok and result.tool_message.tool_call_id == "c1"
    assert "未知工具" in result.tool_message.text
    assert audit.call_args.kwargs["conversation_id"] is None
