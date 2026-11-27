import asyncio
import json

import httpx
import pytest
from langchain_core.messages import AIMessage, AIMessageChunk
from sqlalchemy.exc import SQLAlchemyError
from starlette.requests import ClientDisconnect

from app.api import chat as chat_api
from app.core import agent
from app.db import repository
from app.main import app
from app.schemas.chat import ChatRequest


class ToolModel:
    def bind_tools(self, tools):
        assert "query_logistics" in {tool.name for tool in tools}
        return self

    async def ainvoke(self, messages):
        return AIMessage(content="我查一下", tool_calls=[{
            "id": "c1", "name": "query_logistics", "args": {"order_id": "1001"},
        }])

    async def astream(self, messages):
        assert [message.type for message in messages][-2:] == ["ai", "tool"]
        yield AIMessageChunk(content="正在")
        yield AIMessageChunk(content=[{"type": "text", "text": "派送。"}])


@pytest.fixture
async def client(monkeypatch):
    monkeypatch.setitem(app.dependency_overrides, chat_api.get_model, ToolModel)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield client


async def chat(client, text, conversation_id=None):
    return await client.post("/api/chat", json={
        "user_id": "u1", "message": text, "conversation_id": conversation_id,
    })


def parse_events(response):
    frames = response.text.strip().split("\n\n")
    return [dict(line.split(": ", 1) for line in frame.splitlines()) for frame in frames]


async def test_chat_streams_badge_deltas_and_done(client, fake_repository):
    response = await chat(client, "订单 1001 的物流到哪了")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    *frames, sentinel = parse_events(response)
    assert [json.loads(frame["data"]) for frame in frames] == [
        {"event": "tool", "name": "query_logistics"},
        {"delta": "正在"},
        {"delta": "派送。"},
        {"event": "done", "conversation_id": 1},
    ]
    assert sentinel == {"data": "[DONE]"}
    assert [row.role for row in fake_repository[1]] == ["user", "assistant", "tool", "assistant"]
    assert fake_repository[1][2].tool_call_id == "c1"
    assert fake_repository[1][3].content == "正在派送。"


async def test_chat_validates_empty_and_over_budget_messages(client, fake_repository, monkeypatch):
    monkeypatch.setattr(chat_api.settings, "token_budget", 20)
    assert (await chat(client, "")).status_code == 422
    assert (await chat(client, "喵" * 200)).status_code == 422
    assert fake_repository == {}


async def test_chat_reports_missing_conversation_as_sse_error(client, fake_repository):
    response = await chat(client, "在吗？", conversation_id=99)
    assert response.status_code == 200
    error, = parse_events(response)
    assert error["event"] == "error"
    assert "会话不存在" in json.loads(error["data"])["message"]


async def test_chat_reports_database_failure_as_sse_error(client, monkeypatch):
    async def fail(_):
        raise SQLAlchemyError("unavailable")

    monkeypatch.setattr(repository, "create_conversation", fail)
    error, = parse_events(await chat(client, "在吗？"))
    assert error["event"] == "error"
    assert "数据库暂时不可用" in json.loads(error["data"])["message"]


async def test_chat_stream_failure_keeps_tool_trace_without_partial_reply(client, fake_repository, monkeypatch):
    class InterruptedModel(ToolModel):
        async def astream(self, _):
            yield AIMessageChunk(content="部分回复")
            raise RuntimeError("upstream failed")

    monkeypatch.setitem(app.dependency_overrides, chat_api.get_model, InterruptedModel)
    _, delta, error = parse_events(await chat(client, "在吗？"))
    assert json.loads(delta["data"]) == {"delta": "部分回复"}
    assert error["event"] == "error"
    assert [row.role for row in fake_repository[1]] == ["user", "assistant", "tool"]


async def test_client_disconnect_closes_model_stream_and_unlocks_session(fake_repository):
    closed = asyncio.Event()

    class Model(ToolModel):
        async def astream(self, _):
            try:
                yield AIMessageChunk(content="部分回复")
                yield AIMessageChunk(content="后续回复")
            finally:
                closed.set()

    async def disconnected_send(event):
        if b'"delta"' in event.get("body", b""):
            raise OSError("client closed connection")

    async def unused_receive():
        raise AssertionError("ASGI 2.4 streams detect disconnects during send")

    cid = await repository.create_conversation("u1")
    response = await chat_api.chat(ChatRequest(user_id="u1", conversation_id=cid, message="在吗？"), Model())
    lock = agent._turn_locks.setdefault(cid, asyncio.Lock())
    with pytest.raises(ClientDisconnect):
        await response({"type": "http", "asgi": {"spec_version": "2.4"}}, unused_receive, disconnected_send)

    assert closed.is_set()
    assert not lock.locked()
    assert [row.role for row in fake_repository[cid]] == ["user", "assistant", "tool"]


async def test_rag_sse_uses_shared_generation_context_and_citations(client, fake_repository, monkeypatch):
    from langchain_core.messages import ToolMessage

    from app.tools.infra import ToolRun

    class Router(ToolModel):
        async def ainvoke(self, _messages):
            return AIMessage(content="", tool_calls=[{
                "id": "faq1", "name": "query_faq", "args": {"keyword": "邮费到底怎么算"},
            }])

    class Generator:
        async def astream(self, context):
            assert "邮费到底怎么算" in context[1].text
            assert "[1] 购物 / 运费" in context[1].text
            yield AIMessageChunk(content="满 99 元包邮[1]。")

    citations = [{"n": 1, "chunk_id": 15, "section_path": "购物 / 运费", "question": "运费", "answer": "满 99 元包邮"}]

    async def run_tool(call, _cid, _invalid):
        return ToolRun(call['id'], call['name'], True, ToolMessage(tool_call_id=call['id'], content="证据充分"), citations)

    def build_model(*, rag):
        assert rag
        return Generator()

    monkeypatch.setitem(app.dependency_overrides, chat_api.get_model, Router)
    monkeypatch.setattr(agent, "_run_tool", run_tool)
    monkeypatch.setattr(agent, "get_chat_model", build_model)
    *frames, _sentinel = parse_events(await chat(client, "邮费到底怎么算"))
    assert [json.loads(frame['data']) for frame in frames] == [
        {"event": "tool", "name": "query_faq"},
        {"event": "citations", "items": citations},
        {"delta": "满 99 元包邮[1]。"},
        {"event": "done", "conversation_id": 1},
    ]
    assert fake_repository[1][-1].content == "满 99 元包邮[1]。"
