import json

from fastapi import APIRouter
from sqlalchemy.exc import SQLAlchemyError

from app.config import settings
from app.core import jobs
from app.core.flywheel_reports import CALIBRATION_NAME, COST_NAME, METRIC_LABELS, REPORT_DIR
from app.db import repository

router = APIRouter(prefix="/api/observability", tags=["observability"])


def read_report(name: str) -> dict | None:
    try:
        value = json.loads((REPORT_DIR / f"{name}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(value, dict):
        return None
    if name == COST_NAME and not isinstance(value.get("rows"), list):
        return None
    if name == CALIBRATION_NAME and (
        not isinstance(value.get("recommended_threshold"), (int, float))
        or not isinstance(value.get("distribution"), dict) or not isinstance(value.get("scan"), list)
    ):
        return None
    return value


@router.get("/overview")
async def overview():
    cost = read_report(COST_NAME)
    calibration = read_report(CALIBRATION_NAME)
    try:
        rows = await repository.list_eval_runs(10)
        runs = [{"id": row.id, "triggered_by": row.triggered_by, "dataset_size": row.dataset_size,
                 "metrics": row.metrics, "created_at": row.created_at} for row in rows]
        error = None
    except SQLAlchemyError:
        runs, error = [], "评估轮次暂时读不到"
    return {
        "cost": {"present": cost is not None, "report": cost, "job": jobs.status("cost-report")},
        "evaluation": {"present": bool(runs), "runs": runs, "error": error,
                       "metric_labels": METRIC_LABELS, "job": jobs.status("eval-flywheel")},
        "calibration": {"present": calibration is not None, "report": calibration,
                        "active_threshold": settings.evidence_confidence_threshold,
                        "job": jobs.status("calibrate-confidence")},
    }
