import asyncio
from contextlib import aclosing

import httpx
import pytest
from langchain_core.messages import AIMessage
from sqlalchemy.exc import SQLAlchemyError

from app.core import agent
from app.db import repository
from app.main import app


class Model:
    def __init__(self, first_reply):
        self.first_reply = first_reply
        self.calls = []
        self.bind_count = 0

    def bind_tools(self, _):
        self.bind_count += 1
        return self

    async def ainvoke(self, messages):
        self.calls.append(messages)
        if messages[-1].type == "tool":
            return AIMessage(content="已查到物流和订单。")
        return self.first_reply


async def test_tools_execute_in_parallel_then_converge_once(fake_repository, monkeypatch):
    original = agent.execute_tool_call
    started = []
    both_started = asyncio.Event()

    async def execute(call, cid):
        started.append(call["name"])
        if len(started) == 2:
            both_started.set()
        await asyncio.wait_for(both_started.wait(), timeout=3)
        return await original(call, cid)

    monkeypatch.setattr(agent, "execute_tool_call", execute)
    model = Model(AIMessage(content="我查一下", tool_calls=[
        {"id": "c1", "name": "query_logistics", "args": {"order_id": "1001"}},
        {"id": "c2", "name": "query_order", "args": {"order_id": "1001"}},
    ]))
    result = await agent.run_agent_turn("u1", "查订单和物流", model=model)

    assert result.answer == "已查到物流和订单。"
    assert [run.ok for run in result.tool_runs] == [True, True]
    assert model.bind_count == 1
    assert [m.type for m in model.calls[1]] == ["system", "human", "ai", "tool", "tool"]
    assert [r.role for r in fake_repository[1]] == ["user", "assistant", "tool", "tool", "assistant"]

    model.first_reply = AIMessage(content="接着说。")
    events = [event async for event in agent.stream_agent_turn("u1", "然后呢", 1, model)]
    assert events == [{"type": "delta", "text": "接着说。"}, {"type": "done", "conversation_id": 1}]
    assert [m.content for m in model.calls[-1][1:]] == ["查订单和物流", "已查到物流和订单。", "然后呢"]
    with pytest.raises(agent.ConversationNotFound):
        await agent.run_agent_turn("other-user", "然后呢", 1, model)


async def test_same_conversation_turns_observe_committed_history(fake_repository):
    first_started = asyncio.Event()
    finish_first = asyncio.Event()
    prompts = []

    class PausedModel(Model):
        async def ainvoke(self, messages):
            prompts.append([message.content for message in messages[1:]])
            if messages[-1].content == "第一问":
                first_started.set()
                await finish_first.wait()
            return AIMessage(content="答复")

    model = PausedModel(None)
    cid = await repository.create_conversation("u1")
    first = asyncio.create_task(agent.run_agent_turn("u1", "第一问", cid, model))
    await asyncio.wait_for(first_started.wait(), timeout=3)
    second = asyncio.create_task(agent.run_agent_turn("u1", "第二问", cid, model))
    await asyncio.sleep(0)
    finish_first.set()
    await asyncio.wait_for(asyncio.gather(first, second), timeout=3)
    assert prompts == [["第一问"], ["第一问", "答复", "第二问"]]


async def test_stream_announces_tool_before_execution(fake_repository, monkeypatch):
    executed = False
    original = agent.execute_tool_call

    async def execute(call, cid):
        nonlocal executed
        executed = True
        return await original(call, cid)

    class StreamModel(Model):
        async def astream(self, messages):
            assert messages[-1].type == "tool"
            yield AIMessage(content="已签收。")

    monkeypatch.setattr(agent, "execute_tool_call", execute)
    call = {"id": "c1", "name": "query_logistics", "args": {"order_id": "1001"}}
    model = StreamModel(AIMessage(content="", tool_calls=[call]))
    async with aclosing(agent.stream_agent_turn("u1", "查物流", model=model)) as events:
        assert await anext(events) == {"type": "tool", "name": "query_logistics"}
        assert not executed
        assert await anext(events) == {"type": "delta", "text": "已签收。"}
        assert executed
        assert await anext(events) == {"type": "done", "conversation_id": 1}
    assert model.bind_count == 1


async def test_agent_returns_tool_errors_in_json(fake_repository, monkeypatch):
    model = Model(AIMessage(content="", tool_calls=[{
        "id": "c1", "name": "query_logistics", "args": {},
    }]))
    monkeypatch.setattr(agent, "get_chat_model", lambda: model)
    payload = {"user_id": "u1", "message": "订单在哪"}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/agent", json=payload)
        missing = await client.post("/api/agent", json={**payload, "conversation_id": 99})
        invalid = await client.post("/api/agent", json={**payload, "conversation_id": 0})

    assert response.status_code == 200
    body = response.json()
    assert body["conversation_id"] == 1
    assert body["tool_calls"] == [{"id": "c1", "name": "query_logistics", "args": {}}]
    assert body["tool_results"][0]["ok"] is False
    assert "参数校验失败" in body["tool_results"][0]["content"]
    assert missing.status_code == 404
    assert invalid.status_code == 422


@pytest.mark.parametrize(("error", "status"), [(SQLAlchemyError, 503), (RuntimeError, 502)])
async def test_agent_maps_database_and_upstream_failures(error, status, monkeypatch):
    async def fail(*_):
        raise error("failure")

    monkeypatch.setattr(agent, "run_agent_turn", fail)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/agent", json={"user_id": "u1", "message": "在吗"})
    assert response.status_code == status
