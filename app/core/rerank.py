import asyncio
from math import isfinite

import httpx

from app.config import settings
from app.kb.milvus_client import Hit


async def rerank(query: str, hits: list[Hit], top_k: int) -> list[Hit]:
    if not hits:
        return []
    key = settings.rerank_api_key
    if not key and settings.rerank_base_url.rstrip("/") == "https://api.siliconflow.cn/v1":
        key = settings.siliconflow_api_key or settings.embed_api_key
    if not key:
        raise RuntimeError("请配置 RERANK_API_KEY 或 SILICONFLOW_API_KEY")
    documents = ["\n".join((hit["question"], hit["answer"])) for hit in hits]
    limit = min(top_k, len(hits))
    async with httpx.AsyncClient(timeout=20) as client:
        for attempt in range(2):
            try:
                response = await client.post(
                    settings.rerank_base_url.rstrip("/") + "/rerank",
                    headers={"Authorization": f"Bearer {key.get_secret_value()}"},
                    json={"model": settings.rerank_model, "query": query, "documents": documents, "top_n": limit},
                )
                break
            except (httpx.ConnectError, httpx.ConnectTimeout):
                if attempt:
                    raise
                await asyncio.sleep(0.3)
        response.raise_for_status()
    scores = {}
    for item in response.json()["results"]:
        index, score = item["index"], float(item["relevance_score"])
        if type(index) is not int or not 0 <= index < len(hits) or index in scores or not isfinite(score):
            raise ValueError("重排服务返回了无效的序号或得分")
        scores[index] = score
    if len(scores) < limit:
        raise ValueError("重排服务返回的结果数量不足")
    ranked = sorted(scores, key=lambda index: (-scores[index], index))
    return [{**hits[i], "rerank_score": scores[i]} for i in ranked[:limit]]
