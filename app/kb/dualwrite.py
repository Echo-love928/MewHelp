import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from filelock import AsyncFileLock
from sqlalchemy import select

from app.core.embeddings import embed_texts
from app.db import base, repository
from app.db.models import KnowledgeChunk
from app.kb import milvus_client
from app.kb.dedup import fingerprint
from app.kb.documents import Chunk
from app.kb.sources import ROOT_DIR

_ROOT_LOCK = ROOT_DIR / "data" / ".knowledge-write.lock"
T = TypeVar("T")


def mutation_lock() -> AsyncFileLock:
    # API and CLI share this lock even if the index storage is temporarily unavailable.
    Path(_ROOT_LOCK).parent.mkdir(parents=True, exist_ok=True)
    return AsyncFileLock(_ROOT_LOCK, timeout=2)


async def _finish_thread(operation: Callable[[], T]) -> T:
    task = asyncio.create_task(asyncio.to_thread(operation))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await task
        raise


def new_pending(chunk: Chunk) -> KnowledgeChunk:
    return KnowledgeChunk(
        category=chunk.category, questions=chunk.questions, answer=chunk.answer,
        section_path=chunk.section_path or None, content_type=chunk.content_type,
        is_key_clause=chunk.is_key_clause, vectorize_status="pending",
    )


async def write_pending(chunks: list[Chunk]) -> dict:
    """Insert a single source in one transaction. Link only newly inserted rows."""
    async with mutation_lock(), base.async_session.begin() as session:
        pairs = await session.execute(select(KnowledgeChunk.questions, KnowledgeChunk.answer))
        seen = {fingerprint(question, answer) for question, answer in pairs}
        new_rows = []
        duplicates = []
        for chunk in chunks:
            key = fingerprint(chunk.questions, chunk.answer)
            duplicates.append(key in seen)
            if key not in seen:
                seen.add(key)
                new_rows.append(new_pending(chunk))
        if new_rows:
            session.add_all(new_rows)
            await session.flush()
            for prev, current in zip(new_rows, new_rows[1:]):
                prev.next_chunk_id = current.id
                current.prev_chunk_id = prev.id
    return {"inserted": len(new_rows), "skipped": len(chunks) - len(new_rows), "duplicates": duplicates}


async def vectorize_pending(batch_size: int = 16) -> int:
    if batch_size < 1:
        raise ValueError("批量大小须大于 0")
    total = 0
    while True:
        async with mutation_lock():
            chunks = await repository.list_pending_chunks(batch_size)
            if not chunks:
                return total
            texts = ["\n".join((row.category, row.questions, row.answer)) for row in chunks]
            vectors = await embed_texts(texts)
            records = [
                {"id": row.id, "vector": vector, "question": row.questions, "answer": row.answer}
                for row, vector in zip(chunks, vectors, strict=True)
            ]
            await _finish_thread(lambda: milvus_client.upsert(records))
            await repository.mark_vectorized([row.id for row in chunks])
            total += len(chunks)


async def reset_knowledge() -> None:
    async with mutation_lock():
        # If interrupted after dropping Milvus, the source remains available for rebuilding.
        await repository.mark_all_pending()
        await _finish_thread(milvus_client.drop)
        await repository.clear_knowledge()
