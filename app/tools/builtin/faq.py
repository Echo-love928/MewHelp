from typing import Annotated

from langchain_core.tools import tool
from pydantic import StringConstraints

from app.core import retrieval
from app.core.confidence import snapshot_from_hits
from app.core.rag import assess_evidence, citations_for, format_evidence
from app.tools import registry

Keyword = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)]


@tool
async def query_faq(keyword: Keyword, category: Keyword | None = None) -> dict:
    """查平台政策、公开型号规格和操作流程。keyword 保留用户原话的型号、条件和全部子问题。category 仅在已知知识库精确分类值时提供。"""
    rows = await retrieval.search_knowledge(keyword, category=category)
    snapshot = snapshot_from_hits(rows)
    source, reason = await assess_evidence(keyword, rows)
    if source:
        return {"sufficient": False, "source": source, "reason": reason, "citations": [], "retrieved_snapshot": snapshot,
                "message": "证据不足，请明确说明无法确认"}
    citations = citations_for(rows)
    return {"sufficient": True, "citations": citations, "evidence": format_evidence(citations), "retrieved_snapshot": snapshot,
            "message": "证据充足，请据编号证据回答"}


# 混合检索、重排和证据自评需要多次上游请求。
registry.register(registry.spec_from_langchain_tool(query_faq, source="builtin", timeout=30.0))
