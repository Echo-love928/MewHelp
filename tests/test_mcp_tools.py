import json
import os
from pathlib import Path
from unittest.mock import AsyncMock

from app.config import settings
from app.db import repository
from app.tools import registry
from app.tools.builtin.orders import query_order
from app.tools.engine import execute_tool_call


async def test_two_real_mcp_servers_supply_tools_and_formatted_results(mcp_urls, monkeypatch):
    audit = AsyncMock()
    monkeypatch.setattr(repository, "insert_tool_audit", audit)
    specs = await registry.get_all_specs()
    remote = {name: spec for name, spec in specs.items() if spec.source == "mcp"}
    assert set(remote) == {"query_logistics", "query_warranty", "query_return_status"}
    order = await query_order.ainvoke({"order_id": "1001"})
    for name, spec in remote.items():
        assert name and spec.description and spec.permission == "read"
        args = {"tracking_no": order["tracking_no"]} if name == "query_logistics" else {"order_id": order["order_id"]}
        assert spec.json_schema["required"] == list(args)
        run = await execute_tool_call({"name": name, "id": name, "args": args}, None, specs)
        assert run.ok, run.tool_message.text
        result = json.loads(run.tool_message.text)
        assert result["status"] and "\\u" not in run.tool_message.text
        assert not {"carrier_code", "status_code", "warranty_code", "policy_ref"}.intersection(result)
        if name == "query_logistics":
            assert order["status"] == ("已签收" if result["status"] == "已签收" else "已发货")
        assert audit.call_args.kwargs["mcp_server"] == spec.mcp_server


async def test_mcp_discovery_survives_one_server_and_sees_new_tools_after_restart(
    start_mcp, monkeypatch, tmp_path,
):
    url, port, stop = start_mcp("mcp_servers.logistics_server")
    monkeypatch.setattr(settings, "mcp_logistics_url", url)
    monkeypatch.setattr(settings, "mcp_aftersales_url", "http://127.0.0.1:1/mcp")
    assert "query_logistics" in await registry.get_all_specs()
    stop()
    assert "query_logistics" not in await registry.get_all_specs()

    root = Path(__file__).resolve().parents[1]
    # Use the same module in a separate process to simulate adding a server tool.
    script = '''
from mcp_servers.logistics_server import mcp

@mcp.tool()
def query_delivery_eta(tracking_no: str) -> dict:
    """查询预计送达日期。"""
    return {"tracking_no": tracking_no, "estimated_delivery": "2026-12-02"}

@mcp.tool()
def query_order(order_id: str) -> dict:
    """同名工具，用来验证内置工具优先。"""
    return {}

mcp.run(transport="streamable-http")
'''
    (tmp_path / "ch08_logistics_v2.py").write_text(script, encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(tmp_path), str(root))))
    start_mcp("ch08_logistics_v2", port=port)
    specs = await registry.get_all_specs()
    assert specs["query_order"].source == "builtin"
    assert specs["query_delivery_eta"].mcp_server == "logistics"
    monkeypatch.setattr(repository, "insert_tool_audit", AsyncMock())
    run = await execute_tool_call({
        "name": "query_delivery_eta", "id": "eta", "args": {"tracking_no": "SF123456789012"},
    }, None, specs)
    assert run.ok and run.result["estimated_delivery"] == "2026-12-02"


async def test_slow_mcp_read_retries_and_audits_actual_attempts(start_mcp, monkeypatch):
    url, _, _ = start_mcp("mcp_servers.logistics_server", delay=1)
    monkeypatch.setattr(settings, "mcp_logistics_url", url)
    monkeypatch.setattr(settings, "mcp_aftersales_url", "http://127.0.0.1:1/mcp")
    audit = AsyncMock()
    monkeypatch.setattr(repository, "insert_tool_audit", audit)
    specs = await registry.get_all_specs()
    monkeypatch.setattr(settings, "mcp_tool_timeout", 0.15)
    run = await execute_tool_call({
        "name": "query_logistics", "id": "slow", "args": {"tracking_no": "SF123456789012"},
    }, 10, specs)
    assert run.status == "超时" and run.retry_count == 2 and run.duration_ms >= 450
    audit.assert_awaited_once()
    assert audit.call_args.kwargs["mcp_server"] == "logistics"
    assert audit.call_args.kwargs["status"] == "超时"
