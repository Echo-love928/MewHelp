import os
import subprocess
import sys
from uuid import uuid4

import pytest

from app.config import settings
from app.core import retrieval
from app.db import repository
from app.kb import dualwrite, milvus_client
from app.kb.documents import build_chunks

pytestmark = [pytest.mark.mysql, pytest.mark.milvus]


@pytest.fixture
def collection(monkeypatch):
    name = f"test_kb_{uuid4().hex}"
    monkeypatch.setattr(settings, "milvus_collection", name)
    yield name
    milvus_client.drop(name)


async def test_vectorization_resumes_after_upsert_before_mysql_commit(
    db_session_factory, monkeypatch, collection,
):
    async def embed(texts):
        assert all(" / " not in text and "pending" not in text for text in texts)
        return [[1.0] + [0.0] * 1023 for _ in texts]

    monkeypatch.setattr(dualwrite, "embed_texts", embed)
    chunks = build_chunks("# 物流\n\n## 运费怎么算\n\n满 99 元包邮。\n\n## 发货时间\n\n现货 48 小时发出。", "faq")
    first = await dualwrite.write_pending(chunks)
    assert first["inserted"] == 2
    assert (await dualwrite.write_pending(chunks))["skipped"] == 2
    rows = await repository.list_recent_chunks()
    assert rows[0].prev_chunk_id == rows[1].id
    assert rows[1].next_chunk_id == rows[0].id

    original = repository.mark_vectorized

    async def interrupt(ids):
        if rows[0].id in ids:
            raise RuntimeError("interrupted after upsert")
        await original(ids)

    monkeypatch.setattr(repository, "mark_vectorized", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        await dualwrite.vectorize_pending(batch_size=1)
    assert (await repository.knowledge_stats())["pending"] == 1
    assert milvus_client.count() == 2

    monkeypatch.setattr(repository, "mark_vectorized", original)
    assert await dualwrite.vectorize_pending(batch_size=1) == 1
    assert await dualwrite.vectorize_pending() == 0
    assert (await repository.knowledge_stats())["done"] == milvus_client.count() == 2
    assert all(row.vector_id == str(row.id) for row in await repository.list_recent_chunks())

    async def embed_query(query):
        assert query == "邮费是多少"
        return [1.0] + [0.0] * 1023

    monkeypatch.setattr(retrieval, "embed_query", embed_query)
    hits = await retrieval.search_knowledge("邮费是多少", strategy="vector")
    assert {hit["question"] for hit in hits} == {"运费怎么算", "发货时间"}

    child = subprocess.run(
        [sys.executable, "-c", "from app.kb.milvus_client import count; print(count())"],
        env={**os.environ, "KB_MILVUS_URI": settings.milvus_uri, "KB_MILVUS_COLLECTION": collection},
        capture_output=True, text=True, timeout=15, check=True,
    )
    assert child.stdout.strip() == "2"

    await dualwrite.reset_knowledge()
    assert milvus_client.count() == (await repository.knowledge_stats())["total"] == 0
