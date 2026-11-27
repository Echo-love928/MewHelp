import asyncio
import json

import httpx
import pytest
from sqlalchemy.exc import SQLAlchemyError
from starlette.requests import ClientDisconnect

from app.api import chat as chat_api
from app.graph import runtime
from app.main import app
from app.schemas.chat import ChatRequest


@pytest.fixture
async def client():
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield client


async def chat(client, text, conversation_id=None):
    return await client.post("/api/chat", json={"user_id": "u1", "message": text, "conversation_id": conversation_id})


def parse_events(response):
    return [dict(line.split(": ", 1) for line in frame.splitlines()) for frame in response.text.strip().split("\n\n")]


async def test_chat_maps_graph_events_to_sse(client, monkeypatch):
    actions = [{"type": "transfer_human"}]
    citations = [{"n": 1, "chunk_id": 7, "answer": "签收后七天"}]

    async def stream(user_id, question, cid):
        assert (user_id, question, cid) == ("u1", "查退货", 4)
        yield {"type": "tool", "name": "query_order"}
        yield {"type": "citations", "items": citations}
        yield {"type": "delta", "text": "正在"}
        yield {"type": "delta", "text": "处理。"}
        yield {"type": "actions", "items": actions}
        yield {"type": "done", "conversation_id": 4}

    monkeypatch.setattr(runtime, "stream_turn", stream)
    response = await chat(client, "查退货", 4)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    *frames, sentinel = parse_events(response)
    assert [json.loads(frame["data"]) for frame in frames] == [
        {"event": "tool", "name": "query_order"}, {"event": "citations", "items": citations},
        {"delta": "正在"}, {"delta": "处理。"}, {"event": "actions", "items": actions},
        {"event": "done", "conversation_id": 4},
    ]
    assert sentinel == {"data": "[DONE]"}


async def test_chat_validates_empty_and_over_budget_messages(client, monkeypatch):
    monkeypatch.setattr(chat_api.settings, "token_budget", 20)
    assert (await chat(client, "")).status_code == 422
    assert (await chat(client, "喵" * 200)).status_code == 422


@pytest.mark.parametrize(("error", "message"), [
    (runtime.ConversationNotFound, "会话不存在"),
    (SQLAlchemyError, "数据库暂时不可用"),
    (RuntimeError, "上游模型暂时不可用"),
])
async def test_chat_keeps_trace_and_reports_sse_error(client, monkeypatch, error, message):
    async def stream(*_):
        yield {"type": "tool", "name": "query_order"}
        raise error("failure")

    monkeypatch.setattr(runtime, "stream_turn", stream)
    badge, frame = parse_events(await chat(client, "查订单"))
    assert json.loads(badge["data"])["name"] == "query_order"
    assert frame["event"] == "error" and message in json.loads(frame["data"])["message"]


async def test_client_disconnect_closes_workflow_stream(monkeypatch):
    closed = asyncio.Event()

    async def stream(*_):
        try:
            yield {"type": "delta", "text": "部分回复"}
        finally:
            closed.set()

    async def disconnected_send(event):
        if b'"delta"' in event.get("body", b""):
            raise OSError("client closed connection")

    async def unused_receive():
        raise AssertionError("ASGI 2.4 streams detect disconnects during send")

    monkeypatch.setattr(runtime, "stream_turn", stream)
    response = await chat_api.chat(ChatRequest(user_id="u1", conversation_id=1, message="在吗？"))
    with pytest.raises(ClientDisconnect):
        await response({"type": "http", "asgi": {"spec_version": "2.4"}}, unused_receive, disconnected_send)
    assert closed.is_set()
