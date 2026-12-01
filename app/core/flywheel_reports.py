import json

from app.core.rag_evaluation import atomic_write
from app.kb.sources import ROOT_DIR

REPORT_DIR = ROOT_DIR / "data" / "ch09" / "reports"
COST_NAME = "cost_by_intent"
CALIBRATION_NAME = "confidence_calibration"
METRIC_LABELS = {"recall_at_10": "Recall@10", "mrr": "MRR", "faithfulness": "忠实度", "refusal_rate": "拒答率"}


def write_report(name: str, report: dict, lines: list[str]) -> None:
    atomic_write(REPORT_DIR / f"{name}.txt", "\n".join(lines) + "\n")
    atomic_write(REPORT_DIR / f"{name}.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")
