import json

import httpx
from langchain_core.messages import AIMessage

from app.config import settings
from app.db import repository
from app.graph import nodes, runtime
from app.main import app
from app.tools import business


def events(response):
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "data: [DONE]" in response.text
    return [json.loads(line[6:]) for line in response.text.splitlines()
            if line.startswith("data: {")]


async def test_refund_api_runs_pause_resume_and_creates_ticket(monkeypatch, fake_repository, tmp_path):
    monkeypatch.setattr(settings, "checkpointer_db_path", str(tmp_path / "graph.sqlite"))
    orders = [{"order_id": "1001", "status": "已签收", "product": "猫粮", "amount": 99}]
    monkeypatch.setattr(business, "list_user_orders", lambda user_id: orders)
    fetched = []
    created = []

    def snapshot(order_id):
        fetched.append(order_id)
        return orders[0]

    async def coref(query, history):
        return query

    async def classify(query, context):
        return {"intent": "退款退货", "confidence": 0.95}

    async def expand(query):
        return ["退货", "质量问题", "签收"]

    async def search(*args, **kwargs):
        return [{"id": 2, "question": "适用范围", "answer": "质量问题可申请", "rerank_score": 0.95}]

    async def create_ticket(*args):
        created.append(args)
        return "TK-TEST"

    class Model:
        def bind_tools(self, tools):
            assert [tool.name for tool in tools] == ["submit_refund"]
            return self

        async def ainvoke(self, messages, **kwargs):
            assert messages[0].type == "system" and "1001" not in messages[0].text
            context = messages[2]
            assert context.type == "human" and "1001" in context.text and "[1]" in context.text
            if messages[-1].type == "tool":
                return AIMessage("可提交退款申请。[1]")
            return AIMessage("", tool_calls=[{"id": "refund", "name": "submit_refund", "args": {"order_id": "1001"}}])

    monkeypatch.setattr(business, "order_snapshot", snapshot)
    monkeypatch.setattr(nodes.coref, "resolve", coref)
    monkeypatch.setattr(nodes.intent, "classify", classify)
    monkeypatch.setattr(nodes.query_understanding, "expand_queries", expand)
    monkeypatch.setattr(nodes.retrieval, "search_knowledge", search)
    monkeypatch.setattr(nodes, "get_chat_model", lambda **_: Model())
    monkeypatch.setattr(repository, "create_ticket", create_ticket)

    async with (runtime.graph_lifespan(),
                httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client):
        request = {"user_id": "u1", "message": "我要退款"}
        nonstream = await client.post("/api/agent", json=request)
        assert nonstream.json()["interrupt"] == orders
        first = await client.post("/api/chat", json=request)
        pause, = events(first)
        assert "event: interrupt\n" in first.text
        assert pause["event"] == "interrupt" and pause["orders"] == orders
        assert not fetched
        cid = pause["conversation_id"]
        selection = {"conversation_id": cid, "user_id": "u1", "order_id": "1001"}

        for override in ({"order_id": "9999"}, {"user_id": "other"}):
            invalid = await client.post("/api/actions/resume", json={**selection, **override})
            assert "event: error\n" in invalid.text
        resumed = events(await client.post("/api/actions/resume", json=selection))
        assert [event.get("event", "delta") for event in resumed] == ["citations", "delta", "actions", "done"]
        assert resumed[-2]["items"] == [{"type": "refund_form", "draft": {"order_id": "1001"}}]
        assert fetched == ["1001"] and not created
        repeat = await client.post("/api/actions/resume", json=selection)
        assert "event: error\n" in repeat.text
        assert [(row.role, row.content) for row in fake_repository[cid]] == [
            ("user", "我要退款"), ("assistant", "可提交退款申请。[1]"),
        ]

        invalid = await client.post("/api/actions/create-refund", json={**selection, "reason": "自由输入"})
        assert invalid.status_code == 422 and not created
        result = await client.post("/api/actions/create-refund", json={**selection, "reason": "质量问题"})
        assert result.json() == {"ticket_no": "TK-TEST", "status": "退款申请已提交"}
        assert created == [(cid, "退款申请 订单号=1001 原因=质量问题", "退款")]
