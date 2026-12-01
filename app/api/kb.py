import asyncio
import logging
from collections.abc import Awaitable
from dataclasses import asdict
from typing import Annotated, Literal, TypeVar

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from filelock import Timeout
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from sqlalchemy.exc import SQLAlchemyError

from app.api.jobs import verify_write_origin
from app.config import settings
from app.core import jobs, retrieval
from app.core.embeddings import EmbeddingsUnavailable
from app.db import repository
from app.kb import dualwrite, milvus_client, sources
from app.kb.dedup import fingerprint
from app.kb.documents import Chunk, build_chunks

log = logging.getLogger(__name__)
T = TypeVar("T")


class InputRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def validated(request: Request):
            try:
                return await handler(request)
            except RequestValidationError as exc:
                raise HTTPException(400, "请检查正文、内容类型、材料文件名或检索参数") from exc

        return validated


router = APIRouter(prefix="/api/kb", tags=["knowledge"], route_class=InputRoute)


class DocInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    markdown: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100_000)] | None = None
    filename: str | None = Field(default=None, max_length=80)
    content_type: Literal["faq", "manual", "policy", "spec", "mined"] | None = None

    def chunks(self) -> list[Chunk]:
        if self.filename is not None and self.markdown is None and self.content_type is None:
            chunks = sources.load_source(self.filename)
        elif self.markdown is not None and self.content_type is not None and self.filename is None:
            chunks = build_chunks(self.markdown, self.content_type)
        else:
            raise ValueError("请选择一份材料，或输入 Markdown 正文及内容类型")
        if not chunks:
            raise ValueError("正文里没有可录入的知识")
        return chunks


class IngestInput(DocInput):
    vectorize: bool = False


class SearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)]
    top_k: int | None = Field(default=None, ge=1, le=30)
    route: Literal["dense"] = "dense"


async def read_optional(label: str, operation: Awaitable[T]) -> T | None:
    try:
        return await operation
    except Exception as exc:
        log.warning("%s 读数失败 (%s)", label, type(exc).__name__)
        return None


async def inventory() -> dict:
    stats, count = await asyncio.gather(
        read_optional("MySQL 知识库存", repository.knowledge_stats()),
        read_optional("Milvus 库存", asyncio.to_thread(milvus_client.count)),
    )
    return {
        **dict.fromkeys(("total", "pending", "done", "key_clauses")),
        **(stats or {}),
        "milvus": count,
        "consistent": None if stats is None or count is None else stats["total"] == stats["done"] == count,
    }


def _material_summaries() -> list[dict]:
    summaries = []
    for name, content_type in sources.SOURCE_TYPES.items():
        try:
            summaries.append(sources.source_summary(name, sources.load_source(name)))
        except (OSError, ValueError):
            summaries.append({"filename": name, "content_type": content_type, "error": "材料读不到"})
    return summaries


def _chunk_payload(chunks: list[Chunk], duplicates: list[bool | None]) -> dict:
    return {
        "features": sources.features(chunks),
        "chunks": [
            {**asdict(chunk), "length": len(chunk.answer), "duplicate": duplicate}
            for chunk, duplicate in zip(chunks, duplicates, strict=True)
        ],
    }


def _build(payload: DocInput) -> list[Chunk]:
    try:
        return payload.chunks()
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(503, "暂时读不到材料文件") from exc


@router.get("/overview")
async def overview():
    stock = await inventory()
    staging = await read_optional("MySQL 暂存表", repository.staging_stats())
    recent = await read_optional("MySQL 最近入库", repository.list_recent_chunks())
    return {
        "inventory": stock, "staging": staging, "recent": recent,
        "sources": await asyncio.to_thread(_material_summaries),
        "jobs": [job for job in jobs.list_jobs() if job["name"].startswith("kb-") or job["name"] == "seed-conv"],
    }


@router.post("/preview")
async def preview(payload: DocInput):
    chunks = _build(payload)
    pairs = await read_optional("MySQL 知识指纹", repository.list_chunk_pairs())
    seen = {fingerprint(*pair) for pair in pairs or []}
    duplicates = []
    for chunk in chunks:
        key = fingerprint(chunk.questions, chunk.answer)
        duplicates.append(key in seen if pairs is not None else None)
        seen.add(key)
    return _chunk_payload(chunks, duplicates)


def _upstream_message(exc: Exception) -> str:
    if isinstance(exc, EmbeddingsUnavailable):
        return str(exc)
    if isinstance(exc, Timeout):
        return "知识库正在运行写入作业，请稍后重试"
    return "嵌入服务或 Milvus 暂时不可用，请检查配置与服务状态"


@router.post("/ingest")
async def ingest(payload: IngestInput, request: Request):
    verify_write_origin(request)
    chunks = _build(payload)
    try:
        previous = sources.PREVIOUS_SECTIONS.get(payload.filename)
        result = await dualwrite.write_pending(chunks, previous) if previous else await dualwrite.write_pending(chunks)
    except Timeout as exc:
        raise HTTPException(409, _upstream_message(exc)) from exc
    except SQLAlchemyError as exc:
        raise HTTPException(503, "MySQL 知识库不可用，请检查连接与建表状态") from exc
    duplicates = result.pop("duplicates")
    result.update(_chunk_payload(chunks, duplicates), vectorized=0)
    if payload.vectorize:
        try:
            result["vectorized"] = await dualwrite.vectorize_pending()
        except Exception as exc:
            log.warning("录入后的向量化失败 (%s)", type(exc).__name__)
            raise HTTPException(502, {
                **result,
                "message": f"已入库 {result['inserted']} 块。{_upstream_message(exc)}。可补跑待向量化块。",
            }) from exc
    return result


@router.post("/vectorize")
async def vectorize(request: Request):
    verify_write_origin(request)
    try:
        return {"vectorized": await dualwrite.vectorize_pending()}
    except Timeout as exc:
        raise HTTPException(409, _upstream_message(exc)) from exc
    except SQLAlchemyError as exc:
        raise HTTPException(503, "MySQL 知识库不可用，请检查连接与建表状态") from exc
    except Exception as exc:
        log.warning("补向量失败 (%s)", type(exc).__name__)
        raise HTTPException(502, _upstream_message(exc)) from exc


@router.post("/search")
async def search(payload: SearchInput):
    try:
        hits = await retrieval.search_knowledge(payload.query, payload.top_k, strategy="vector")
        return {"route": "dense", "hits": [hit for hit in hits if hit["score"] >= settings.retrieval_min_score]}
    except Exception as exc:
        log.warning("知识检索失败 (%s)", type(exc).__name__)
        raise HTTPException(502, _upstream_message(exc)) from exc


@router.get("/staging")
async def staging(
    after_id: Annotated[int, Query(ge=0, le=2**64 - 1)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    status: Literal["extracted", "kept", "discarded"] | None = None,
):
    try:
        rows = await repository.list_staging(after_id, limit + 1, status)
    except SQLAlchemyError as exc:
        raise HTTPException(503, "MySQL 暂存表暂时读不到") from exc
    return {"rows": rows[:limit], "next_after_id": rows[limit - 1].id if len(rows) > limit else None}
