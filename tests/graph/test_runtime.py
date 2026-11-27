import asyncio

import pytest
from langchain_core.messages import AIMessage

from app.config import settings
from app.db import repository
from app.graph import nodes, runtime


@pytest.fixture
def checkpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "checkpointer_db_path", str(tmp_path / "checkpoints.sqlite"))


async def test_checkpoint_continues_after_restart_and_clears_actions(checkpoint, fake_repository, monkeypatch):
    seen = []

    async def classify(query, **_):
        return {"intent": "投诉" if query == "我要投诉" else "订单", "confidence": 0.95}

    class Model:
        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages, **kwargs):
            seen.extend(msg.text for msg in messages[1:])
            return AIMessage("请提供订单号。")

    monkeypatch.setattr(nodes.intent, "classify", classify)
    monkeypatch.setattr(nodes, "get_chat_model", lambda **_: Model())
    async with runtime.graph_lifespan():
        first = await runtime.run_turn("u1", "我要投诉", None)
    cid = first["conversation_id"]

    async def fail(_):
        raise AssertionError("已存在的 checkpoint 应接管历史")

    monkeypatch.setattr(repository, "list_messages", fail)
    async with runtime.graph_lifespan():
        second = await runtime.run_turn("u1", "我要查订单", cid)
        with pytest.raises(runtime.ConversationNotFound):
            await runtime.run_turn("other", "查订单", cid)

    assert len(first["state"]["suggested_actions"]) == 2
    assert second["state"]["suggested_actions"] == []
    assert second["state"]["trace"]["steps"] == 1
    assert seen == ["我要投诉", first["state"]["answer"], "我要查订单"]


async def test_same_conversation_turns_serialize_and_import_old_audit(checkpoint, fake_repository, monkeypatch):
    first_started = asyncio.Event()
    finish_first = asyncio.Event()
    prompts = []

    async def classify(_, **kwargs):
        return {"intent": "订单", "confidence": 0.95}

    class Model:
        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages, **kwargs):
            prompts.append([message.text for message in messages[1:]])
            if messages[-1].text == "第一问":
                first_started.set()
                await finish_first.wait()
            return AIMessage("答复")

    monkeypatch.setattr(nodes.intent, "classify", classify)
    monkeypatch.setattr(nodes, "get_chat_model", lambda **_: Model())
    cid = await repository.create_conversation("u1")
    await repository.append_message(cid, "user", "历史问题")
    await repository.append_message(cid, "assistant", "历史答复")
    async with runtime.graph_lifespan():
        first = asyncio.create_task(runtime.run_turn("u1", "第一问", cid))
        await asyncio.wait_for(first_started.wait(), timeout=3)
        second = asyncio.create_task(runtime.run_turn("u1", "第二问", cid))
        await asyncio.sleep(0)
        finish_first.set()
        await asyncio.wait_for(asyncio.gather(first, second), timeout=3)
    assert prompts == [["历史问题", "历史答复", "第一问"], ["历史问题", "历史答复", "第一问", "答复", "第二问"]]


async def test_stream_filters_intermediate_text(checkpoint, fake_repository, monkeypatch):
    calls = 0

    async def classify(_, **kwargs):
        return {"intent": "物流", "confidence": 0.95}

    class Model:
        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                return AIMessage("中间草稿", tool_calls=[{
                    "name": "query_logistics", "id": "c1", "args": {"tracking_no": "SF123456789012"},
                }])
            assert messages[-1].tool_call_id == "c1"
            return AIMessage("已签收。")

    monkeypatch.setattr(nodes.intent, "classify", classify)
    monkeypatch.setattr(nodes, "get_chat_model", lambda **_: Model())
    async with runtime.graph_lifespan():
        events = [event async for event in runtime.stream_turn("u1", "查物流", None)]
    assert events == [{"type": "tool", "name": "query_logistics"},
                      {"type": "delta", "text": "已签收。"}, {"type": "done", "conversation_id": 1}]
    assert [(row.role, row.content) for row in fake_repository[1]] == [("user", "查物流"), ("assistant", "已签收。")]
