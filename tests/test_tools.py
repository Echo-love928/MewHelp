import asyncio

import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool

from app.tools import business, registry
from app.tools.infra import execute_tool_call


@pytest.mark.parametrize(("tool", "args", "fields"), [
    (business.query_order, {"order_id": "1001"}, {"status", "amount", "created_at", "product", "tracking_no"}),
    (business.query_product, {"product_name": "猫粮"}, {"price", "stock", "spec"}),
    (business.query_logistics, {"tracking_no": "SF123456789012"}, {"status", "location", "timeline"}),
])
async def test_mock_tools_return_repeatable_results(tool, args, fields):
    data = await tool.ainvoke(args)
    assert data == await tool.ainvoke(args)
    assert fields <= data.keys()


async def test_demo_order_has_consistent_logistics():
    order = await business.query_order.ainvoke({"order_id": "1001"})
    result = await business.query_logistics.ainvoke({"tracking_no": order["tracking_no"]})
    assert result["tracking_no"] == order["tracking_no"]
    assert order["status"] == ("已签收" if result["status"] == "已签收" else "已发货")


def test_registry_hides_injected_conversation_id_from_model():
    assert {tool.name for tool in registry.get_all_tools()} == {
        "query_order", "query_product", "query_logistics", "query_faq", "create_ticket", "submit_refund",
    }
    schema = convert_to_openai_tool(business.create_ticket)["function"]["parameters"]
    assert set(schema["properties"]) == {"description", "ticket_type"}


@pytest.mark.parametrize(("name", "attempts"), [("query_order", 2), ("create_ticket", 1)])
async def test_timeout_retries_reads_only(name, attempts, monkeypatch):
    calls = 0

    class SlowTool:
        async def ainvoke(self, _):
            nonlocal calls
            calls += 1
            await asyncio.sleep(1)

    monkeypatch.setattr(registry, "get_tool", lambda _: SlowTool())
    result = await execute_tool_call({"name": name, "id": "c1", "args": {}}, 12, timeout=.01, max_retries=1)
    assert not result.ok
    assert result.tool_message.status == "error"
    assert "超时" in result.tool_message.content
    assert calls == attempts


async def test_transient_read_error_recovers(monkeypatch):
    calls = 0

    class FlakyTool:
        async def ainvoke(self, _):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("transient")
            return {"status": "已签收"}

    monkeypatch.setattr(registry, "get_tool", lambda _: FlakyTool())
    result = await execute_tool_call({"name": "query_order", "id": "c1", "args": {}}, 12)
    assert result.ok
    assert "已签收" in result.tool_message.content
    assert calls == 2


async def test_unknown_tool_returns_matching_error_message():
    result = await execute_tool_call({"name": "not_a_tool", "id": "c1", "args": {}}, 12)
    assert not result.ok
    assert result.tool_message.tool_call_id == "c1"
    assert "未知工具" in result.tool_message.content
