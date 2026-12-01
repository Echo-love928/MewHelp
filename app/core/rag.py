import asyncio
from typing import TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.config import settings
from app.core.llm import structured
from app.core.prompts import RAG_ANSWER_SYSTEM, SELF_CHECK_SYSTEM
from app.core.retrieval import arrange_head_tail
from app.kb.milvus_client import Hit


class Citation(TypedDict):
    n: int
    chunk_id: int
    section_path: str
    question: str
    answer: str
    content_type: str


class EvidenceCheck(BaseModel):
    useful: bool
    reason: str = Field(description="证据是否足够的简短理由")


def citations_for(hits: list[Hit]) -> list[Citation]:
    return [Citation(n=n, chunk_id=hit["id"], section_path=hit.get("section_path", ""),
                     question=hit["question"], answer=hit["answer"], content_type=hit.get("content_type", ""))
            for n, hit in enumerate(arrange_head_tail(hits), 1)]


def format_evidence(citations: list[dict]) -> str:
    return "\n\n".join(
        f"[{item.get('n', n)}] {item.get('section_path') or item['question']}\n"
        f"问题：{item['question']}\n{item['answer']}"
        for n, item in enumerate(citations, 1)
    )


def answer_messages(query: str, citations: list[dict]) -> list[BaseMessage]:
    return [SystemMessage(RAG_ANSWER_SYSTEM),
            HumanMessage(f"问题：{query}\n\n证据：\n{format_evidence(citations)}")]


def retrieval_failure(hits: list[Hit]) -> str | None:
    if not hits:
        return "没有召回证据"
    score = hits[0].get("rerank_score", 0)
    return f"最高重排分 {score:.4f} 低于阈值" if score < settings.rerank_min_score else None


async def assess_evidence(query: str, hits: list[Hit]) -> tuple[str | None, str | None]:
    if reason := retrieval_failure(hits):
        return "retrieval_low_conf", reason
    return await check_sufficient(query, hits)


async def check_sufficient(query: str, hits: list[Hit]) -> tuple[str | None, str | None]:
    check = await asyncio.wait_for(structured(
        EvidenceCheck, SELF_CHECK_SYSTEM, f"问题：{query}\n\n证据：\n{format_evidence(citations_for(hits))}",
        temperature=0,
    ), timeout=25)
    return (None, None) if check.useful else ("self_check", check.reason)
