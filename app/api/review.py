import logging
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, StringConstraints
from sqlalchemy.exc import SQLAlchemyError

from app.api.jobs import verify_write_origin
from app.core import jobs
from app.db import repository
from app.kb import review

router = APIRouter(prefix="/api/review", tags=["review"])
logger = logging.getLogger(__name__)
ReviewStatus = Literal["待审", "通过", "驳回"]
ITEM_FIELDS = ("id", "normalized_question", "ai_suggested_answer", "occurrence_count",
               "review_status", "approved_answer", "created_at", "updated_at")


class ApproveRequest(BaseModel):
    approved_answer: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8000)]


def _item(row) -> dict:
    return {field: getattr(row, field) for field in ITEM_FIELDS}


@router.get("/queue")
async def queue(status: ReviewStatus | Literal["全部"] = "待审"):
    try:
        rows, counts = await repository.list_review_queue(None if status == "全部" else status)
        pending_merge = await repository.count_unmatched_low_conf()
    except SQLAlchemyError:
        raise HTTPException(503, "暂时无法读取审核队列") from None
    return {"items": [_item(row) for row in rows], "counts": counts, "pending_merge": pending_merge,
            "job": jobs.status("flywheel")}


@router.get("/{review_id}")
async def detail(review_id: int):
    try:
        item, questions = await repository.get_review_detail(review_id)
    except SQLAlchemyError:
        raise HTTPException(503, "暂时无法读取审核详情") from None
    if item is None:
        raise HTTPException(404, "审核项不存在")
    fields = ("id", "raw_question", "source", "reason", "created_at", "retrieved_chunks")
    return {**_item(item), "raw_questions": [{field: getattr(row, field) for field in fields} for row in questions]}


async def _decide(review_id: int, answer: str | None) -> dict:
    try:
        return _item(await review.decide(review_id, answer))
    except review.ReviewNotFound:
        raise HTTPException(404, "审核项不存在") from None
    except review.ReviewAlreadyClosed:
        raise HTTPException(409, "仅待审项可以审核") from None
    except Exception:
        logger.exception("审核 %s 提交失败", review_id)
        message = "知识库写入失败，请稍后重试" if answer is not None else "审核提交失败，请稍后重试"
        raise HTTPException(503, message) from None


@router.post("/{review_id}/approve")
async def approve(review_id: int, body: ApproveRequest, request: Request):
    verify_write_origin(request)
    return await _decide(review_id, body.approved_answer)


@router.post("/{review_id}/reject")
async def reject(review_id: int, request: Request):
    verify_write_origin(request)
    return await _decide(review_id, None)
