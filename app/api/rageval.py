import json
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError

from app.api.jobs import verify_write_origin
from app.core import jobs
from app.core.rag_evaluation import REPORT_FILE
from app.db import repository
from app.db.models import FAITH_STATUSES

router = APIRouter(prefix="/api/rag-eval", tags=["rag-eval"])
FaithStatus = Literal["未解决", "已解决", "无需解决"]


class CaseDisposition(BaseModel):
    status: FaithStatus
    resolution: str | None = Field(default=None, max_length=300)


def read_report() -> dict | None:
    try:
        report = json.loads(REPORT_FILE.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(report, dict) or any(not isinstance(report.get(key), dict)
                                           for key in ("meta", "retrieval", "evidence_coverage")):
        return None
    if report.get("generation") is not None and not isinstance(report["generation"], dict):
        return None
    return report


@router.get("/overview")
async def overview():
    job = jobs.status("eval-rag")
    report = read_report()
    if report is None:
        return {"present": False, "generation_done": False, "job": job}
    generation = report.get("generation")
    cases = (generation or {}).get("faithfulness_cases") or []
    case_ids = {case["eval_id"] for case in cases if isinstance(case, dict) and isinstance(case.get("eval_id"), str)}
    size = report["meta"].get("dataset_size") or 0
    try:
        statuses = await repository.faith_case_status_map(case_ids)
        _, ledger = await repository.list_faith_cases(None, 1, 1)
        confirmed = sum(status == "已解决" for status in statuses.values())
    except SQLAlchemyError:
        ledger, confirmed = None, None
    hallucination = {
        "judged": len(case_ids), "confirmed": confirmed, "size": size, "ledger": ledger,
        "judge_rate": len(case_ids) / size if generation is not None and size else None,
        "confirmed_rate": confirmed / size if generation is not None and size and confirmed is not None else None,
    }
    generation_done = generation is not None and report.get("generation_state", "finished") == "finished"
    return {**report, "present": True, "generation_done": generation_done, "job": job,
            "hallucination": hallucination}


@router.get("/faith-cases")
async def list_cases(status: FaithStatus | None = None, page: Annotated[int, Query(ge=1)] = 1,
                     size: Annotated[int, Query(ge=1, le=100)] = 10):
    try:
        rows, counts = await repository.list_faith_cases(status, page, size)
    except SQLAlchemyError:
        raise HTTPException(503, "编造个案台账暂时读不到") from None
    fields = ("id", "eval_id", "bucket", "query", "strategy", "answer", "reason", "citations", "judge_model",
              "status", "seen_count", "first_seen_at", "last_seen_at", "resolution", "resolved_at")
    return {"items": [{field: getattr(row, field) for field in fields} for row in rows], "counts": counts,
            "page": page, "size": size, "total": counts[status] if status else sum(counts.values())}


@router.post("/faith-cases/{case_id}/status")
async def disposition(case_id: int, body: CaseDisposition, request: Request):
    verify_write_origin(request)
    if body.status != FAITH_STATUSES[0] and not (body.resolution or "").strip():
        raise HTTPException(400, "请填写处置说明")
    try:
        updated = await repository.set_faith_case_status(case_id, body.status, body.resolution)
    except SQLAlchemyError:
        raise HTTPException(503, "暂时无法更新编造个案") from None
    if not updated:
        raise HTTPException(404, "编造个案不存在")
    return {"id": case_id, "status": body.status}
