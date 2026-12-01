import json
import logging
from dataclasses import dataclass

from filelock import AsyncFileLock
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, field_validator

from app.core.llm import get_chat_model
from app.core.prompts import FLYWHEEL_NORMALIZE_PROMPT
from app.db import repository
from app.kb.sources import ROOT_DIR

logger = logging.getLogger(__name__)
CANDIDATE_LIMIT = 200


class NormalizeResult(BaseModel):
    normalized_question: str = Field(min_length=1, max_length=512)
    matched_question_id: int | None = Field(strict=True)
    ai_suggested_answer: str = Field(min_length=1, max_length=8000)

    @field_validator("normalized_question", "ai_suggested_answer", mode="before")
    @classmethod
    def strip_text(cls, value):
        return value.strip() if isinstance(value, str) else value


@dataclass
class BatchResult:
    processed: int = 0
    created: int = 0
    merged: int = 0
    skipped: int = 0


async def normalize_question(raw_question: str, candidates: list[dict]) -> NormalizeResult:
    payload = json.dumps({"raw_question": raw_question, "candidates": candidates}, ensure_ascii=False)
    reply = await get_chat_model(temperature=0).bind(response_format={"type": "json_object"}).ainvoke([
        SystemMessage(FLYWHEEL_NORMALIZE_PROMPT), HumanMessage(payload),
    ])
    result = NormalizeResult.model_validate_json(reply.text)
    if result.matched_question_id is not None and all(
        candidate["id"] != result.matched_question_id for candidate in candidates
    ):
        raise ValueError("模型返回了未提供的审核候选 ID")
    return result


async def process_pending(limit: int = 100) -> BatchResult:
    if limit < 1:
        raise ValueError("批次大小须大于 0")
    directory = ROOT_DIR / "data"
    directory.mkdir(exist_ok=True)
    stats = BatchResult()
    # Cron and manual jobs share the lock. A new item becomes a candidate for the next question.
    async with AsyncFileLock(directory / ".flywheel.lock", timeout=0):
        truncated = False
        for row in await repository.fetch_unmatched_low_conf(limit):
            history = await repository.list_review_candidates(CANDIDATE_LIMIT + 1)
            if len(history) > CANDIDATE_LIMIT and not truncated:
                logger.warning("审核队列超过 %s 条，查重仅使用最近更新的候选", CANDIDATE_LIMIT)
                truncated = True
            candidates = [{"id": item.id, "normalized_question": item.normalized_question}
                          for item in history[:CANDIDATE_LIMIT]]
            try:
                result = await normalize_question(row.raw_question, candidates)
            except Exception as exc:
                logger.warning("低置信度问题 %s 标准化失败，将留待重试（%s）", row.id, type(exc).__name__)
                stats.skipped += 1
                continue
            outcome = await repository.match_review_item(
                row.id, result.normalized_question, result.ai_suggested_answer, result.matched_question_id,
            )
            if outcome is None:
                continue
            stats.processed += 1
            stats.created += outcome == "created"
            stats.merged += outcome == "merged"
    return stats
