from fastapi import APIRouter

from app.api.kb import inventory
from app.api.rageval import read_report

router = APIRouter(prefix="/api/admin", tags=["admin"])


@router.get("/overview")
async def overview():
    stock = await inventory()
    report = read_report()
    evaluation = {"state": "empty", "summary": "还没有评估报告"}
    if report is not None:
        best = (report.get("best") or {}).get("mrr")
        refusal = (report.get("generation") or {}).get("refusal_rate")
        evaluation = {"state": "ready", "summary": "四策略分桶评估", "metrics": {
            "最佳 MRR": f"{best:.3f}" if best is not None else None,
            "评估集题数": report["meta"].get("dataset_size"),
            "库外拒答率": f"{refusal:.1%}" if refusal is not None else None,
        }}
    if stock["consistent"] is None:
        state = "unavailable"
        missing = "MySQL" if stock["total"] is None else "Milvus"
        if stock["total"] is None and stock["milvus"] is None:
            missing = "MySQL 和 Milvus"
        summary = f"{missing} 暂时读不到"
    elif not stock["consistent"]:
        state, summary = "attention", "知识块与向量尚未对齐"
    elif not stock["total"]:
        state, summary = "empty", "知识库还没有录入材料"
    else:
        state, summary = "ready", "知识块与向量已对齐"
    return {"modules": {
        "kb": {"state": state, "summary": summary, "metrics": {
            "知识块": stock["total"], "待向量化": stock["pending"], "Milvus": stock["milvus"],
        }},
        "review": {"state": "unavailable", "summary": "审核队列尚未接入"},
        "rag-eval": evaluation,
        "topics": {"state": "unavailable", "summary": "问题池尚未接入"},
        "acceptance": {"state": "unavailable", "summary": "验收看板尚未接入"},
    }}
