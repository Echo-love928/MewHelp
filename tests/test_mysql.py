import json
from pathlib import Path

import httpx
import pytest
from langchain_core.messages import AIMessage, AIMessageChunk
from sqlalchemy import text

from app.api.chat import get_model
from app.db import repository
from app.db.models import Message, Ticket
from app.main import app
from app.tools.business import query_faq
from app.tools.infra import execute_tool_call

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

    result = await query_faq.ainvoke({"keyword": "退货政策"})
    assert len(result["hits"]) == 1
    assert "7 天无理由" in result["hits"][0]["answer"]
    assert (await query_faq.ainvoke({"keyword": "邮费"}))["hits"] == []
    assert (await query_faq.ainvoke({"keyword": "运费"}))["hits"][0]["question"] == "运费怎么算"
    assert await repository.search_faq("%") == []


async def test_ticket_uses_system_conversation_and_updates_status(db_session_factory):
    cid = await repository.create_conversation("u1")
    other_cid = await repository.create_conversation("u2")
    run = await execute_tool_call({
        "name": "create_ticket", "id": "call_ticket",
        "args": {"description": "转人工处理破损商品", "ticket_type": "售后", "conversation_id": other_cid},
    }, cid)
    assert run.ok

    number = json.loads(run.tool_message.content)["ticket_no"]
    async with db_session_factory() as session:
        ticket = await session.get(Ticket, number)
        assert ticket.conversation_id == cid
        assert ticket.ticket_type == "售后"
        assert ticket.status == "待处理"
    assert (await repository.get_conversation(cid)).status == "已转人工"
    assert (await repository.get_conversation(other_cid)).status == "进行中"


async def test_chat_stream_records_complete_turn_in_mysql(db_session_factory, monkeypatch):
    class Model:
        def bind_tools(self, _):
            return self

        async def ainvoke(self, _):
            return AIMessage(content="", tool_calls=[{
                "name": "query_logistics", "id": "c1", "args": {"order_id": "1001"},
            }])

        async def astream(self, messages):
            assert messages[-1].tool_call_id == "c1"
            yield AIMessageChunk(content="物流")
            yield AIMessageChunk(content="已签收。")

    monkeypatch.setitem(app.dependency_overrides, get_model, Model)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/chat", json={"user_id": "u1", "message": "查物流"})
    assert response.status_code == 200
    *frames, sentinel = response.text.strip().split("\n\n")
    assert sentinel == "data: [DONE]"
    events = [json.loads(frame.removeprefix("data: ")) for frame in frames]
    assert events[:-1] == [
        {"event": "tool", "name": "query_logistics"},
        {"delta": "物流"},
        {"delta": "已签收。"},
    ]
    assert events[-1]["event"] == "done"
    rows = await repository.list_messages(events[-1]["conversation_id"])
    assert [row.role for row in rows] == ["user", "assistant", "tool", "assistant"]
    assert rows[1].tool_calls[0]["id"] == rows[2].tool_call_id
    assert rows[-1].content == "物流已签收。"
