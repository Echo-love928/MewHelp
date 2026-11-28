import json
from unittest.mock import AsyncMock

import httpx
import pytest
from langchain_core.messages import AIMessage

from app.config import settings
from app.db import repository
from app.graph import nodes, runtime
from app.main import app
from app.tools import mcp_client


def events(response):
    assert response.status_code == 200 and "data: [DONE]" in response.text
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]


@pytest.mark.parametrize("confirmed", [True, False])
async def test_ticket_preview_pauses_every_call_and_only_confirmed_ticket_executes(
    confirmed, fake_repository, monkeypatch, tmp_path,
):
    monkeypatch.setattr(settings, "checkpointer_db_path", str(tmp_path / "ticket.sqlite"))
    monkeypatch.setattr(nodes.coref, "resolve", AsyncMock(side_effect=lambda query, history: query))
    monkeypatch.setattr(nodes.intent, "classify", AsyncMock(return_value={"intent": "人工", "confidence": 1.0}))
    monkeypatch.setattr(mcp_client, "fetch_mcp_specs", AsyncMock(return_value=[]))
    create = AsyncMock(return_value="T-CH08")
    audit = AsyncMock()
    monkeypatch.setattr(repository, "create_ticket", create)
    monkeypatch.setattr(repository, "insert_tool_audit", audit)
    args = {"ticket_type": "售后", "description": "猫砂盆漏电"}

    class Model:
        offered = []

        def bind_tools(self, tools):
            self.offered = [tool.name for tool in tools]
            return self

        async def ainvoke(self, messages, **kwargs):
            if messages[-1].type == "tool":
                assert "create_ticket" not in self.offered
                first, duplicate = messages[-2:]
                assert "一次只处理一个" in duplicate.text
                assert ("T-CH08" if confirmed else "用户取消了本次建工单") in first.text
                return AIMessage("工单 T-CH08 已提交" if confirmed else "已取消工单")
            assert "create_ticket" in self.offered
            return AIMessage("", tool_calls=[
                {"id": "read", "name": "query_order", "args": {"order_id": "1001"}},
                {"id": "ticket", "name": "create_ticket", "args": args},
                {"id": "duplicate", "name": "create_ticket", "args": args},
            ])

    monkeypatch.setattr(nodes, "get_chat_model", lambda **_: Model())
    async with runtime.graph_lifespan(), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test",
    ) as client:
        initial = events(await client.post("/api/chat", json={"user_id": "u1", "message": "帮我跟进猫砂盆漏电"}))
        preview = initial[-1]
        assert preview["kind"] == "confirm_ticket" and preview["preview"] == args
        audit.assert_not_awaited()
        create.assert_not_awaited()
        cid = preview["conversation_id"]
        resume = {"conversation_id": cid, "user_id": "u1", "interrupt_id": preview["interrupt_id"]}
        for bad in ({"confirmed": confirmed, "interrupt_id": "stale"}, {"order_id": "1001"}):
            response = await client.post("/api/actions/resume", json={**resume, **bad})
            assert "event: error" in response.text
        for bad in ({}, {"confirmed": "false"}, {"confirmed": False, "order_id": "1001"}):
            response = await client.post("/api/actions/resume", json={**resume, **bad})
            assert response.status_code == 422
        resumed = events(await client.post("/api/actions/resume", json={**resume, "confirmed": confirmed}))
        assert resumed[-1] == {"event": "done", "conversation_id": cid}
        assert ("T-CH08" if confirmed else "已取消") in "".join(event.get("delta", "") for event in resumed)
        duplicate = await client.post("/api/actions/resume", json={**resume, "confirmed": confirmed})
        assert "event: error" in duplicate.text

    assert create.await_count == int(confirmed)
    rows = [entry.kwargs for entry in audit.await_args_list]
    assert [row["tool_call_id"] for row in rows] == ["read", "ticket", "duplicate"]
    assert [row["status"] for row in rows] == ["成功", "成功" if confirmed else "权限拒绝", "权限拒绝"]
    assert rows[1]["arguments"] == args and rows[1]["retry_count"] == 0
