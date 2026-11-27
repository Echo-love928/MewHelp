from fastapi import APIRouter

from app.api.kb import inventory

router = APIRouter(prefix="/api/admin", tags=["admin"])


@router.get("/overview")
async def overview():
    stock = await inventory()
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
        "topics": {"state": "unavailable", "summary": "问题池尚未接入"},
        "acceptance": {"state": "unavailable", "summary": "验收看板尚未接入"},
    }}
