from typing import Annotated

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy.exc import SQLAlchemyError

from app.core.taxonomy import LABEL2ID
from app.db import repository

router = APIRouter(prefix="/api/topics", tags=["topics"])


@router.get("/distribution")
async def distribution():
    try:
        return await repository.topic_distribution()
    except SQLAlchemyError:
        raise HTTPException(503, "主题分布暂时读不到，请检查数据库和主题表") from None


@router.get("/questions")
async def questions(label: str, page: Annotated[int, Query(ge=1)] = 1,
                    size: Annotated[int, Query(ge=1, le=100)] = 20):
    if label not in LABEL2ID:
        raise HTTPException(400, f"未知主题类目：{label}")
    try:
        return await repository.topic_questions(label, page, size)
    except SQLAlchemyError:
        raise HTTPException(503, "类目问题暂时读不到，请检查数据库和主题表") from None
