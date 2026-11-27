from math import isfinite

from openai import AsyncOpenAI

from app.config import settings

EMBED_DIM = 1024


class EmbeddingsUnavailable(RuntimeError):
    pass


async def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    key = settings.embed_api_key or settings.siliconflow_api_key
    if not key:
        raise EmbeddingsUnavailable("请在 .env 配置 EMBED_API_KEY 或 SILICONFLOW_API_KEY")
    async with AsyncOpenAI(
        base_url=settings.embed_base_url,
        api_key=key.get_secret_value(),
        timeout=25,
        max_retries=1,
    ) as client:
        response = await client.embeddings.create(model=settings.embed_model, input=texts)
    rows = sorted(response.data, key=lambda item: item.index)
    if [row.index for row in rows] != list(range(len(texts))):
        raise EmbeddingsUnavailable("嵌入服务返回的向量数量或索引异常")
    vectors = [row.embedding for row in rows]
    if any(len(vector) != EMBED_DIM or not all(map(isfinite, vector)) for vector in vectors):
        raise EmbeddingsUnavailable(f"嵌入服务须为每条输入返回 {EMBED_DIM} 维有限数值向量")
    return vectors


async def embed_query(text: str) -> list[float]:
    (vector,) = await embed_texts([text])
    return vector
