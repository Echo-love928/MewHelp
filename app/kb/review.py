import logging
from contextlib import nullcontext

from sqlalchemy import select

from app.db import base
from app.db.models import KnowledgeChunk, ReviewQueue
from app.kb import dualwrite
from app.kb.dedup import fingerprint
from app.kb.documents import Chunk

logger = logging.getLogger(__name__)


class ReviewNotFound(Exception):
    pass


class ReviewAlreadyClosed(Exception):
    pass


async def decide(review_id: int, approved_answer: str | None = None) -> ReviewQueue:
    new_vector_id = None
    lock = dualwrite.mutation_lock() if approved_answer is not None else nullcontext()
    async with lock:
        try:
            async with base.async_session.begin() as session:
                item = await session.get(ReviewQueue, review_id, with_for_update=True)
                if item is None:
                    raise ReviewNotFound
                if item.review_status != "待审":
                    raise ReviewAlreadyClosed
                if approved_answer is None:
                    item.review_status = "驳回"
                else:
                    chunk = Chunk("审核补录", item.normalized_question, approved_answer,
                                  f"人工审核 / 缺口 {review_id}", "faq")
                    _, new_rows = await dualwrite.write_pending_in_session(session, [chunk])
                    if new_rows:
                        row = new_rows[0]
                        new_vector_id = row.id
                    else:
                        key = fingerprint(chunk.questions, chunk.answer)
                        rows = await session.scalars(select(KnowledgeChunk).order_by(KnowledgeChunk.id))
                        row = next(row for row in rows if fingerprint(row.questions, row.answer) == key)
                    await dualwrite.vectorize_chunks([row])
                    row.vector_id = str(row.id)
                    row.vectorize_status = "done"
                    item.approved_answer = approved_answer
                    item.review_status = "通过"
                await session.flush()
                await session.refresh(item)
                return item
        except BaseException:
            # Milvus may have accepted the row before a flush or SQL commit failed.
            if new_vector_id is not None:
                try:
                    await dualwrite.remove_vectors([new_vector_id])
                except Exception:
                    logger.exception("审核 %s 回滚时无法删除向量 %s", review_id, new_vector_id)
            raise
