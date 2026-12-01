import logging
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field, StringConstraints
from sqlalchemy.exc import SQLAlchemyError

from app.api.jobs import verify_write_origin
from app.db import repository
from app.graph import runtime

router = APIRouter(tags=["feedback"])
logger = logging.getLogger("uvicorn.error").getChild(__name__)


class FeedbackRequest(BaseModel):
    conversation_id: Annotated[int, Field(gt=0)]
    rating: Literal["up", "down"]
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=12000)]


@router.post("/api/feedback")
async def feedback(body: FeedbackRequest, request: Request):
    verify_write_origin(request)
    if body.rating == "up":
        logger.info("收到有帮助反馈 conv=%s", body.conversation_id)
        return {"ok": True}
    try:
        if await repository.get_conversation(body.conversation_id) is None:
            raise HTTPException(404, "会话不存在")
        try:
            chunks = await runtime.feedback_snapshot(body.conversation_id, body.question)
        except Exception as exc:
            logger.warning("反馈快照读取失败 conv=%s (%s)", body.conversation_id, type(exc).__name__)
            chunks = None
        await repository.insert_low_confidence(
            body.conversation_id, body.question, "user_feedback", "用户反馈未解决", chunks,
        )
    except SQLAlchemyError:
        raise HTTPException(503, "反馈暂时无法保存") from None
    return {"ok": True}
