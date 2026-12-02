from fastapi import APIRouter
from sqlalchemy.exc import SQLAlchemyError

from app.api.acceptance import overview as classifier_acceptance
from app.api.kb import inventory
from app.api.observability import read_report as read_flywheel_report
from app.api.rageval import read_report
from app.config import settings
from app.core.flywheel_reports import CALIBRATION_NAME, COST_NAME
from app.db import repository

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
    try:
        counts = await repository.review_counts()
        pending_merge = await repository.count_unmatched_low_conf()
        if pending_merge:
            review_summary = "有新问题待查重归并"
        else:
            review_summary = "有知识缺口等待审核" if counts["待审"] else "没有待审的知识缺口"
        review = {"state": "attention" if pending_merge or counts["待审"] else "ready",
                  "summary": review_summary, "metrics": {"待归并": pending_merge, **counts}}
    except SQLAlchemyError:
        review = {"state": "unavailable", "summary": "审核队列暂时读不到"}
    calibration = read_flywheel_report(CALIBRATION_NAME)
    active = settings.evidence_confidence_threshold
    recommended = calibration["recommended_threshold"] if calibration else None
    cost = read_flywheel_report(COST_NAME)
    if recommended is not None and abs(recommended - active) > 1e-9:
        observation_state, observation_summary = "attention", "推荐阈值已更新，请回填配置"
    elif calibration or cost:
        observation_state, observation_summary = "ready", "查看意图成本、评估趋势与阈值校准"
    else:
        observation_state, observation_summary = "empty", "可运行成本统计、飞轮评估和阈值校准"
    acceptance = await classifier_acceptance()
    classified = acceptance["classified"]
    topics = {"state": "unavailable", "summary": "主题表暂不可用"}
    if classified is not None:
        topics = {"state": "ready" if classified else "empty", "summary": "按主题查看已归类的低置信度问题",
                  "metrics": {"归类问题": classified}}
    return {"modules": {
        "kb": {"state": state, "summary": summary, "metrics": {
            "知识块": stock["total"], "待向量化": stock["pending"], "Milvus": stock["milvus"],
        }},
        "review": review,
        "observability": {"state": observation_state, "summary": observation_summary, "metrics": {
            "在用阈值": f"{active:.2f}", "推荐阈值": f"{recommended:.2f}" if recommended is not None else None,
        }},
        "rag-eval": evaluation,
        "topics": topics,
        "acceptance": {"state": "ready" if acceptance["all_pass"] else "attention", "summary": "分类器验收与重跑",
                       "metrics": {"已通过": f"{acceptance['passed']}/{acceptance['total']}",
                                   "分类器": "在线" if acceptance["classifier"]["online"] else "离线"}},
    }}
