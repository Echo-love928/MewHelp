from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Path, Query, Response
from pydantic import BaseModel

from app.db import repository

router = APIRouter(prefix="/api/conversations", tags=["conversations"])
UserId = Annotated[str, Query(min_length=1, max_length=64)]
ConversationId = Annotated[int, Path(gt=0, le=2**63 - 1)]


class ConversationView(BaseModel):
    id: int
    status: str
    created_at: datetime
    updated_at: datetime
    preview: str
    has_summary: bool


class DialogMessage(BaseModel):
    id: int
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime


@router.get("")
async def list_conversations(user_id: UserId, response: Response) -> list[ConversationView]:
    response.headers["Cache-Control"] = "no-store"
    return await repository.list_conversations(user_id)


@router.get("/{conversation_id}/messages")
async def list_messages(
    conversation_id: ConversationId, user_id: UserId, response: Response,
) -> list[DialogMessage]:
    conversation = await repository.get_conversation(conversation_id)
    if conversation is None or conversation.user_id != user_id:
        raise HTTPException(status_code=404, detail="会话不存在")
    response.headers["Cache-Control"] = "no-store"
    return [
        DialogMessage(id=row.id, role=row.role, content=row.content, created_at=row.created_at)
        for row in await repository.list_dialog_messages(conversation_id)
    ]
