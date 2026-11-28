import asyncio
import json
from pathlib import Path

import httpx
import pytest
from langchain_core.messages import AIMessage
from sqlalchemy import select, text

from app.config import settings
from app.core import summarizer
from app.db import repository
from app.db.models import Message, Ticket, ToolAuditLog
from app.graph import nodes, runtime
from app.main import app
from app.tools.engine import execute_tool_call
from app.tools.registry import get_builtin_spec

pytestmark = pytest.mark.mysql


async def test_ddl_conversation_defaults_and_message_json(db_session_factory):
    async with db_session_factory() as session:
        tables = (await session.execute(text("SHOW TABLES"))).scalars().all()
    assert {"conversations", "faq", "messages", "tickets"} <= set(tables)

    cid = await repository.create_conversation("u1")
    conversation = await repository.get_conversation(cid)
    assert conversation.user_id == "u1"
    assert conversation.status == "进行中"
    assert conversation.created_at is not None
    call = {"id": "c1", "name": "query_order", "args": {"order_id": "1001"}}
    await repository.append_message(cid, "user", content="查订单")
    assistant_id = await repository.append_message(cid, "assistant", tool_calls=[call])
    async with db_session_factory() as session:
        assistant = await session.get(Message, assistant_id)
        assert assistant.tool_calls == [call]
        assert assistant.content is None
    assert [row.role for row in await repository.list_messages(cid)] == ["user", "assistant"]


async def test_seed_is_idempotent_and_faq_matches_literal_keywords(db_session_factory):
    seed = Path(__file__).resolve().parents[1] / "sql" / "ch02-seed.sql"
    async with db_session_factory.begin() as session:
        connection = await session.connection()
        for _ in range(2):
            for statement in seed.read_text(encoding="utf-8").split(";"):
                if statement.strip():
                    await connection.exec_driver_sql(statement)

    rows = await repository.search_faq("退货政策")
    assert len(rows) == 1
    assert "7 天无理由" in rows[0].answer
    assert await repository.search_faq("邮费") == []
    assert (await repository.search_faq("运费"))[0].question == "运费怎么算"
    assert await repository.search_faq("%") == []


async def test_ticket_uses_system_conversation_without_transferring(db_session_factory):
    cid = await repository.create_conversation("u1")
    other_cid = await repository.create_conversation("u2")
    call = {
        "name": "create_ticket", "id": "call_ticket",
        "args": {"description": "转人工处理破损商品", "ticket_type": "售后", "conversation_id": other_cid},
    }
    specs = {"create_ticket": get_builtin_spec("create_ticket")}
    assert (await execute_tool_call(call, cid, specs, confirmed=True)).status == "校验拦下"
    del call["args"]["conversation_id"]
    assert (await execute_tool_call(call, cid, specs)).status == "权限拒绝"
    run = await execute_tool_call(call, cid, specs, confirmed=True)
    assert run.ok
    replay = await execute_tool_call(call, cid, specs, confirmed=True)
    assert replay.tool_message.text == run.tool_message.text

    number = json.loads(run.tool_message.content)["ticket_no"]
    async with db_session_factory() as session:
        ticket = await session.get(Ticket, number)
        assert ticket.conversation_id == cid
        assert ticket.ticket_type == "售后"
        assert ticket.status == "待处理"
        rows = (await session.scalars(
            select(ToolAuditLog).where(ToolAuditLog.tool_call_id == "call_ticket").order_by(ToolAuditLog.id)
        )).all()
        assert [row.status for row in rows] == ["校验拦下", "权限拒绝", "成功", "成功"]
        assert rows[-1].arguments == call["args"] and rows[-1].retry_count == 0
        assert rows[-1].tool_source == "builtin" and rows[-1].duration_ms >= 0
    assert (await repository.get_conversation(cid)).status == "进行中"
    assert (await repository.get_conversation(other_cid)).status == "进行中"


async def test_tool_audit_allows_no_conversation_or_an_unlinked_id(db_session_factory):
    for cid, status in [(None, "失败"), (2**63, "超时")]:
        await repository.insert_tool_audit(
            conversation_id=cid, tool_call_id=None, tool_name="audit_schema_probe", tool_source="mcp",
            mcp_server="logistics", arguments={"单号": "测试"}, result_summary=None, status=status,
            error_message="测试错误", retry_count=2, duration_ms=None,
        )
    async with db_session_factory() as session:
        rows = (await session.scalars(
            select(ToolAuditLog).where(ToolAuditLog.tool_name == "audit_schema_probe").order_by(ToolAuditLog.id)
        )).all()
        assert [(row.conversation_id, row.status) for row in rows] == [(None, "失败"), (2**63, "超时")]
        assert all(row.arguments == {"单号": "测试"} and row.mcp_server == "logistics" for row in rows)


async def test_chat_stream_records_complete_turn_in_mysql(db_session_factory, monkeypatch, tmp_path, mcp_urls):
    async def classify(_, **kwargs):
        return {"intent": "物流", "confidence": 0.95}

    async def resolve(query, history):
        return query

    class Model:
        def bind_tools(self, _):
            return self

        async def ainvoke(self, messages, **kwargs):
            if messages[-1].type == "tool":
                assert messages[-1].tool_call_id == "c1"
                return AIMessage("物流已签收。")
            return AIMessage(content="", tool_calls=[{
                "name": "query_logistics", "id": "c1", "args": {"tracking_no": "SF123456789012"},
            }])

    monkeypatch.setattr(settings, "checkpointer_db_path", str(tmp_path / "checkpoints.sqlite"))
    monkeypatch.setattr(nodes.intent, "classify", classify)
    monkeypatch.setattr(nodes.coref, "resolve", resolve)
    monkeypatch.setattr(nodes, "get_chat_model", lambda **_: Model())
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test",
    ) as client:
        response = await client.post("/api/chat", json={"user_id": "u1", "message": "查物流"})
    assert response.status_code == 200
    *frames, sentinel = response.text.strip().split("\n\n")
    assert sentinel == "data: [DONE]"
    events = [json.loads(frame.removeprefix("data: ")) for frame in frames]
    assert events[:-1] == [
        {"event": "tool", "name": "query_logistics"},
        {"delta": "物流已签收。"},
    ]
    assert events[-1]["event"] == "done"
    rows = await repository.list_messages(events[-1]["conversation_id"])
    assert [row.role for row in rows] == ["user", "assistant"]
    assert rows[-1].content == "物流已签收。"


async def test_ch07_summary_segments_and_conversation_preview(db_session_factory, monkeypatch):
    monkeypatch.setattr(settings, "summary_inject_segments", 2)
    cid = await repository.create_conversation("ch07-preview")
    conversation = await repository.get_conversation(cid)
    assert (conversation.summary, conversation.summary_upto_msg_id, conversation.layer1_from_msg_id) == (
        None, None, None,
    )
    first = await repository.append_message(cid, "user", "第一问")
    await repository.append_message(cid, "tool", "工具原文")
    second = await repository.append_message(cid, "assistant", "第一答")
    third = await repository.append_message(cid, "user", "第二问")
    fourth = await repository.append_message(cid, "assistant", "第二答")
    assert await repository.count_messages_after(cid, first) == 4
    assert await repository.count_messages_after(cid, fourth) == 0
    assert [row.id for row in await repository.list_dialog_messages(cid, after_id=first, upto_id=third)] == [second, third]
    await repository.update_conversation_summary(cid, "投影", 0)
    assert (await repository.get_conversation(cid)).summary == "投影"
    await repository.update_layer1_from(cid, fourth)
    await repository.update_layer1_from(cid, second)
    assert await repository.append_summary_segment(cid, first, second, "第一段") == 1
    assert await repository.append_summary_segment(cid, first, second, "重复任务") == 1
    assert await repository.append_summary_segment(cid, third, third, "第二段") == 2
    assert await repository.append_summary_segment(cid, fourth, fourth, "第三段") == 3
    assert await repository.list_summary_segments(cid, 2) == ["第二段", "第三段"]
    assert await repository.list_summary_segments(cid) == ["第一段", "第二段", "第三段"]
    conversation = await repository.get_conversation(cid)
    assert (conversation.summary, conversation.summary_upto_msg_id, conversation.layer1_from_msg_id) == (
        "第二段\n\n第三段", fourth, fourth,
    )
    newer = await repository.create_conversation("ch07-preview")
    await repository.create_conversation("other")
    items = await repository.list_conversations("ch07-preview")
    assert [(item["id"], item["preview"], item["has_summary"]) for item in items] == [
        (newer, "", False), (cid, "第一问", True),
    ]


async def test_ch07_runtime_archives_complete_turn_without_waiting_for_model(db_session_factory, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "checkpointer_db_path", str(tmp_path / "checkpoints.sqlite"))
    monkeypatch.setattr(settings, "context_window_max_tokens", 240)
    started = asyncio.Event()
    finish = asyncio.Event()
    prompts = []

    async def resolve(query, history):
        return query

    async def classify(query, **_):
        return {"intent": "订单", "confidence": 1.0}

    class Model:
        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages, **kwargs):
            prompts.append([message.text for message in messages])
            return AIMessage("正在核对订单处理进度。" * 13)

    async def summarize(old_summary, dialog):
        assert not old_summary
        assert "订单 1742" in dialog and "正在核对订单处理进度" in dialog
        assert "第二个问题" not in dialog
        started.set()
        await finish.wait()
        return "用户咨询订单 1742 的处理进度。"

    monkeypatch.setattr(nodes.coref, "resolve", resolve)
    monkeypatch.setattr(nodes.intent, "classify", classify)
    monkeypatch.setattr(nodes, "get_chat_model", lambda **_: Model())
    monkeypatch.setattr(summarizer, "summarize_dialog", summarize)
    async with runtime.graph_lifespan():
        first = await runtime.run_turn("ch07-flow", "订单 1742 的处理进度如何？", None)
        cid = first["conversation_id"]
        await runtime.run_turn("ch07-flow", "第二个问题：另一个订单在哪里？", cid)
        await asyncio.wait_for(started.wait(), 3)
        rows = await repository.list_dialog_messages(cid)
        assert (await repository.get_conversation(cid)).layer1_from_msg_id == rows[1].id
        task = summarizer._tasks[cid]
        assert not task.done()
        finish.set()
        await asyncio.wait_for(task, 3)
        assert await repository.list_summary_segments(cid) == ["用户咨询订单 1742 的处理进度。"]
        final = await runtime.run_turn("ch07-flow", "最开始那笔呢？", cid)
        assert any("早前对话摘要" in text and "订单 1742" in text for text in prompts[-1])
        assert rows[0].content not in prompts[-1]
        assert len(final["state"]["messages"]) == 6
