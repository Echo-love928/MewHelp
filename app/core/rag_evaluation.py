import asyncio
import json
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field

from app.core.llm import get_chat_model, structured
from app.core.prompts import ANSWER_COVERAGE_SYSTEM, FAITHFULNESS_SYSTEM
from app.core.rag import answer_messages, format_evidence
from app.kb.sources import ROOT_DIR

REPORT_DIR = ROOT_DIR / "data" / "ch04" / "reports"
REPORT_FILE = REPORT_DIR / "rag_eval.json"
TIMEOUT = 45


class AnswerCoverage(BaseModel):
    covered: int = Field(ge=0)
    reason: str


class Faithfulness(BaseModel):
    faithful: bool
    reason: str


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


async def generate_answer(query: str, citations: list[dict]) -> str:
    model = get_chat_model(rag=True)
    reply = await asyncio.wait_for(model.ainvoke(answer_messages(query, citations)), timeout=TIMEOUT)
    if not reply.text.strip():
        raise ValueError("生成返回空答案")
    return reply.text


async def judge_coverage(query: str, points: list[str], answer: str) -> float:
    payload = json.dumps(dict(question=query, points=points, answer=answer), ensure_ascii=False)
    result = await asyncio.wait_for(structured(AnswerCoverage, ANSWER_COVERAGE_SYSTEM, payload, temperature=0), TIMEOUT)
    return min(result.covered, len(points)) / len(points)


async def judge_faithfulness(query: str, answer: str, citations: list[dict]) -> Faithfulness:
    payload = f"问题：{query}\n\n证据：\n{format_evidence(citations)}\n\n待判答案：\n{answer}"
    return await asyncio.wait_for(structured(Faithfulness, FAITHFULNESS_SYSTEM, payload, temperature=0), TIMEOUT)
