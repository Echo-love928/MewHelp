import asyncio

from app.config import settings
from app.core.embeddings import embed_query
from app.kb import milvus_client


async def search_knowledge(query: str, top_k: int | None = None) -> list[milvus_client.Hit]:
    vector = await embed_query(query)
    limit = settings.retrieval_top_k if top_k is None else top_k
    hits = await asyncio.to_thread(milvus_client.search, vector, limit)
    return [hit for hit in hits if hit["score"] >= settings.retrieval_min_score]
