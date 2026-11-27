import httpx
import pytest
from sqlalchemy.exc import SQLAlchemyError

from app.graph import runtime
from app.main import app


async def test_agent_serializes_turn_and_suggested_actions(monkeypatch):
    async def run(user_id, message, cid):
        assert (user_id, message, cid) == ("u1", "我要投诉", None)
        return {"conversation_id": 5, "state": {
            "answer": "我理解您的心情。", "tool_calls": [], "tool_results": [],
            "suggested_actions": [{"type": "transfer_human"}, {"type": "create_ticket", "draft": {
                "description": "我要投诉", "ticket_type": "投诉",
            }}],
        }}

    monkeypatch.setattr(runtime, "run_turn", run)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/agent", json={"user_id": "u1", "message": "我要投诉"})
    assert response.status_code == 200
    body = response.json()
    assert body["conversation_id"] == 5 and body["answer"]
    assert body["tool_calls"] == body["tool_results"] == []
    assert [item["type"] for item in body["suggested_actions"]] == ["transfer_human", "create_ticket"]


@pytest.mark.parametrize(("error", "status"), [
    (runtime.ConversationNotFound, 404), (SQLAlchemyError, 503), (RuntimeError, 502),
])
async def test_agent_maps_workflow_failures(error, status, monkeypatch):
    async def fail(*_):
        raise error("failure")

    monkeypatch.setattr(runtime, "run_turn", fail)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/agent", json={"user_id": "u1", "message": "在吗"})
    assert response.status_code == status
