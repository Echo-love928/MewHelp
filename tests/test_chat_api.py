import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models import FakeListChatModel
from langchain_core.messages import AIMessageChunk
from starlette.requests import ClientDisconnect

from app.api import chat as chat_api
from app.core.memory import SessionStore
from app.main import app
from app.schemas.chat import ChatRequest


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(chat_api, "store", SessionStore())
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def chat(client, text, session_id="s1"):
    return client.post("/api/chat", json={"session_id": session_id, "message": text})


def parse_events(response):
    frames = response.text.strip().split("\n\n")
    return [dict(line.split(": ", 1) for line in frame.splitlines()) for frame in frames]


def test_chat_streams_multiple_deltas_and_done(client):
    model = FakeListChatModel(responses=["你好呀"])
    app.dependency_overrides[chat_api.get_model] = lambda: model

    response = chat(client, "在吗？")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    *deltas, last = parse_events(response)
    assert len(deltas) > 1
    assert "".join(json.loads(event["data"])["delta"] for event in deltas) == "你好呀"
    assert last == {"data": "[DONE]"}


def test_chat_passes_history_only_to_the_matching_session(client):
    prompts = []

    class Model:
        async def astream(self, messages):
            prompts.append(messages)
            yield AIMessageChunk(content=[{"type": "text", "text": "答复"}])

    app.dependency_overrides[chat_api.get_model] = Model

    assert chat(client, "第一问").status_code == 200
    assert chat(client, "第二问").status_code == 200
    assert chat(client, "另一个会话", session_id="s2").status_code == 200

    assert [message.type for message in prompts[1]] == ["system", "human", "ai", "human"]
    assert [message.content for message in prompts[1][1:]] == ["第一问", "答复", "第二问"]
    assert [message.content for message in prompts[2][1:]] == ["另一个会话"]


def test_chat_validates_empty_message(client):
    assert chat(client, "").status_code == 422


def test_chat_rejects_an_over_budget_message(client, monkeypatch):
    monkeypatch.setattr(chat_api.settings, "token_budget", 20)
    assert chat(client, "喵" * 200).status_code == 422
    assert chat_api.store.get("s1") == []


def test_chat_stream_failure_sends_error_and_does_not_save_partial_turn(client):
    model = FakeListChatModel(responses=["部分回复"], error_on_chunk_number=1)
    app.dependency_overrides[chat_api.get_model] = lambda: model

    response = chat(client, "在吗？")

    assert response.status_code == 200
    delta, error = parse_events(response)
    assert json.loads(delta["data"]) == {"delta": "部"}
    assert error["event"] == "error"
    assert json.loads(error["data"])["message"]
    assert chat_api.store.get("s1") == []


async def test_client_disconnect_closes_model_stream_and_unlocks_session(monkeypatch):
    monkeypatch.setattr(chat_api, "store", SessionStore())
    closed = asyncio.Event()

    class Model:
        async def astream(self, _):
            try:
                yield AIMessageChunk(content="部分回复")
                yield AIMessageChunk(content="后续回复")
            finally:
                closed.set()

    async def disconnected_send(event):
        if event["type"] == "http.response.body":
            raise OSError("client closed connection")

    async def unused_receive():
        raise AssertionError("ASGI 2.4 streams detect disconnects during send")

    response = await chat_api.chat(ChatRequest(session_id="s1", message="在吗？"), Model())
    with pytest.raises(ClientDisconnect):
        await response(
            {"type": "http", "asgi": {"spec_version": "2.4"}},
            unused_receive,
            disconnected_send,
        )

    assert closed.is_set()
    assert not chat_api.store.turn_lock("s1").locked()
    assert chat_api.store.get("s1") == []


async def test_concurrent_turns_in_one_session_observe_committed_history(monkeypatch):
    monkeypatch.setattr(chat_api, "store", SessionStore())
    first_started = asyncio.Event()
    second_waiting = asyncio.Event()
    finish_first = asyncio.Event()
    prompts = []

    turn_lock = chat_api.store.turn_lock

    def track_lock(session_id):
        if first_started.is_set():
            second_waiting.set()
        return turn_lock(session_id)

    class Model:
        async def astream(self, messages):
            prompts.append([message.content for message in messages[1:]])
            if messages[-1].content == "第一问":
                first_started.set()
                await finish_first.wait()
            yield AIMessageChunk(content="答复")

    monkeypatch.setattr(chat_api.store, "turn_lock", track_lock)
    monkeypatch.setitem(app.dependency_overrides, chat_api.get_model, Model)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        first = asyncio.create_task(chat(client, "第一问"))
        await asyncio.wait_for(first_started.wait(), timeout=5)
        second = asyncio.create_task(chat(client, "第二问"))
        await asyncio.wait_for(second_waiting.wait(), timeout=5)
        finish_first.set()
        await asyncio.wait_for(asyncio.gather(first, second), timeout=5)

    assert prompts == [["第一问"], ["第一问", "答复", "第二问"]]
