from datetime import datetime
from types import SimpleNamespace

import httpx

from app.db import repository
from app.main import app


async def test_conversation_list_and_history_authorize_by_user(monkeypatch):
    now = datetime(2026, 7, 16)
    found = {"id": 5, "status": "进行中", "created_at": now, "updated_at": now,
             "preview": "第一问", "has_summary": True}

    async def list_conversations(user_id):
        return [found] if user_id == "u1" else []

    async def get_conversation(cid):
        return SimpleNamespace(user_id="u1") if cid == 5 else None

    async def list_dialog_messages(cid):
        assert cid == 5
        return [SimpleNamespace(id=13, role="user", content="第一问", created_at=now),
                SimpleNamespace(id=18, role="assistant", content="第一答", created_at=now)]

    monkeypatch.setattr(repository, "list_conversations", list_conversations)
    monkeypatch.setattr(repository, "get_conversation", get_conversation)
    monkeypatch.setattr(repository, "list_dialog_messages", list_dialog_messages)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/conversations", params={"user_id": "u1"})
        assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
        assert [(item["id"], item["preview"], item["has_summary"]) for item in response.json()] == [
            (5, "第一问", True),
        ]
        assert (await client.get("/api/conversations", params={"user_id": "u2"})).json() == []
        history = await client.get("/api/conversations/5/messages", params={"user_id": "u1"})
        assert [(item["role"], item["content"]) for item in history.json()] == [
            ("user", "第一问"), ("assistant", "第一答"),
        ]
        assert (await client.get("/api/conversations/5/messages", params={"user_id": "u2"})).status_code == 404
        assert (await client.get("/api/conversations/9/messages", params={"user_id": "u1"})).status_code == 404
