import asyncio
import json
import logging
from typing import Literal

import httpx

from app.config import settings
from app.core.embeddings import embed_query
from app.core.query_understanding import QueryRewrite, understand
from app.core.rerank import rerank
from app.kb import milvus_client

Strategy = Literal["vector", "bm25", "hybrid", "hybrid_rerank"]
STRATEGIES = ("vector", "bm25", "hybrid", "hybrid_rerank")
logger = logging.getLogger(__name__)


def arrange_head_tail[T](items: list[T]) -> list[T]:
    return items if len(items) < 3 else [items[0], *items[2:], items[1]]


async def search_knowledge(
    query: str, top_k: int | None = None, *, strategy: Strategy = "hybrid_rerank",
    category: str | None = None, content_type: str | None = None, collection: str | None = None,
    rewrite: QueryRewrite | None = None, vector: list[float] | None = None,
) -> list[milvus_client.Hit]:
    if strategy not in STRATEGIES:
        raise ValueError(f"未知检索策略 {strategy}")
    query = query.strip()
    if not query:
        return []
    limit = settings.retrieval_top_k if top_k is None else top_k
    if limit < 1:
        raise ValueError("top_k 须大于 0")
    expr = " and ".join(
        f"{field} == {json.dumps(value, ensure_ascii=False)}"
        for field, value in (("category", category), ("content_type", content_type)) if value
    )
    if strategy == "bm25":
        return await asyncio.to_thread(milvus_client.bm25_search, query, limit, expr, collection)
    if strategy == "vector":
        vector = await embed_query(query) if vector is None else vector
        return await asyncio.to_thread(milvus_client.dense_search, vector, limit, expr, collection)

    if strategy == "hybrid_rerank":
        rewrite = rewrite if rewrite is not None else await understand(query)
    dense_query = rewrite.standard if rewrite else query
    bm25_query = " ".join(dict.fromkeys((query, dense_query, *(rewrite.expanded if rewrite else []))))
    vector = await embed_query(dense_query) if vector is None else vector
    candidates = max(settings.retrieval_candidates, limit)
    if strategy == "hybrid":
        return await asyncio.to_thread(milvus_client.hybrid_search, vector, bm25_query, candidates, limit, expr, collection)
    hits = await asyncio.to_thread(milvus_client.hybrid_search, vector, bm25_query, candidates, candidates, expr, collection)
    ranked = await rerank(query, hits, limit)
    if not ranked or dense_query == query or ranked[0]["rerank_score"] >= settings.rerank_min_score:
        return ranked

    # Keep the original ranking unless normalization clears the mechanical gate.
    try:
        normalized = await asyncio.wait_for(rerank(dense_query, hits, limit), timeout=8)
    except (httpx.HTTPError, TimeoutError, ValueError) as exc:
        logger.info("改写问法重排失败，沿用原问法结果（%s）", type(exc).__name__)
        return ranked
    if normalized and normalized[0]["rerank_score"] >= settings.rerank_min_score:
        return normalized
    return ranked
