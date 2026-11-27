import httpx
from sqlalchemy.exc import SQLAlchemyError

from app.db import repository
from app.main import app


async def test_create_ticket_validates_input_and_uses_existing_tool(fake_repository, monkeypatch):
    cid = await repository.create_conversation("u1")
    calls = []

    async def create(cid, description, category):
        calls.append((cid, description, category))
        return "T123"

    monkeypatch.setattr(repository, "create_ticket", create)
    path = "/api/actions/create-ticket"
    payload = {"conversation_id": cid, "description": " 猫砂盆故障 ", "ticket_type": "售后"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.post(path, json={**payload, "ticket_type": "其他"})).status_code == 422
        assert (await client.post(path, json={**payload, "description": " "})).status_code == 422
        assert (await client.post(path, json={**payload, "conversation_id": cid + 100})).status_code == 404
        response = await client.post(path, json=payload)
    assert response.status_code == 200
    assert response.json() == {"ticket_no": "T123", "status": "待处理"}
    assert calls == [(cid, "猫砂盆故障", "售后")]


async def test_create_ticket_handles_database_error(fake_repository, monkeypatch):
    cid = await repository.create_conversation("u1")

    async def fail(*_):
        raise SQLAlchemyError("unavailable")

    monkeypatch.setattr(repository, "create_ticket", fail)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/actions/create-ticket", json={
            "conversation_id": cid, "description": "订单错误", "ticket_type": "投诉",
        })
    assert response.status_code == 503
