from typing import Any
from uuid import uuid4

from sqlalchemy import String, case, cast, delete, func, select, update
from sqlalchemy.dialects.mysql import insert

from app.db import base
from app.db.models import (
    FAITH_STATUSES, Conversation, FaithCase, Faq, KnowledgeChunk, LowConfidenceQuestion, Message,
    QaExtractionStaging, Ticket,
)


async def insert_low_confidence(conversation_id: int | None, raw_question: str,
                                source: str, reason: str | None) -> int:
    async with base.async_session.begin() as session:
        row = LowConfidenceQuestion(conversation_id=conversation_id, raw_question=raw_question,
                                    source=source, reason=reason)
        session.add(row)
    return row.id


async def upsert_faith_case(*, eval_id: str, bucket: str, query: str, strategy: str, answer: str,
                            reason: str, citations: list[dict], judge_model: str) -> bool:
    values = dict(bucket=bucket, query=query, strategy=strategy, answer=answer,
                  reason=reason, citations=citations, judge_model=judge_model)
    async with base.async_session.begin() as session:
        # The initial no-op on conflict serializes writers to the same eval ID.
        statement = insert(FaithCase).values(eval_id=eval_id, seen_count=0, **values)
        await session.execute(statement.on_duplicate_key_update(eval_id=FaithCase.eval_id))
        row = await session.scalar(select(FaithCase).where(FaithCase.eval_id == eval_id).with_for_update())
        recurrence = row.status != FAITH_STATUSES[0]
        for key, value in values.items():
            setattr(row, key, value)
        row.status = FAITH_STATUSES[0]
        row.resolution = None
        row.seen_count += 1
        row.last_seen_at = func.now()
    return recurrence


async def list_faith_cases(status: str | None, page: int, size: int) -> tuple[list[FaithCase], dict[str, int]]:
    counts = dict.fromkeys(FAITH_STATUSES, 0)
    stmt = select(FaithCase)
    if status:
        stmt = stmt.where(FaithCase.status == status)
    stmt = stmt.order_by(FaithCase.status, FaithCase.last_seen_at.desc(), FaithCase.id.desc())
    async with base.async_session() as session:
        count_rows = await session.execute(select(FaithCase.status, func.count()).group_by(FaithCase.status))
        counts.update({state: count for state, count in count_rows})
        rows = list(await session.scalars(stmt.offset((page - 1) * size).limit(size)))
    return rows, counts


async def set_faith_case_status(case_id: int, status: str, resolution: str | None) -> bool:
    resolution = (resolution or "").strip()
    if status not in FAITH_STATUSES or (status != FAITH_STATUSES[0] and not resolution):
        raise ValueError("处置时请填写说明")
    async with base.async_session.begin() as session:
        row = await session.get(FaithCase, case_id, with_for_update=True)
        if not row:
            return False
        row.status = status
        row.resolution = resolution if status != FAITH_STATUSES[0] else None
        row.resolved_at = func.now() if row.resolution else None
    return True


async def faith_case_status_map(ids: set[str]) -> dict[str, str]:
    if not ids:
        return {}
    async with base.async_session() as session:
        rows = await session.execute(select(FaithCase.eval_id, FaithCase.status).where(FaithCase.eval_id.in_(ids)))
        return {eval_id: status for eval_id, status in rows}


async def resolved_faith_cases() -> list[FaithCase]:
    stmt = select(FaithCase).where(FaithCase.status != FAITH_STATUSES[0], FaithCase.citations.is_not(None))
    async with base.async_session() as session:
        return list(await session.scalars(stmt.order_by(FaithCase.eval_id)))


async def create_conversation(user_id: str) -> int:
    async with base.async_session.begin() as session:
        conversation = Conversation(user_id=user_id)
        session.add(conversation)
    return conversation.id


async def get_conversation(conversation_id: int) -> Conversation | None:
    async with base.async_session() as session:
        return await session.get(Conversation, conversation_id)


async def append_message(
    conversation_id: int,
    role: str,
    content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    tool_call_id: str | None = None,
) -> int:
    async with base.async_session.begin() as session:
        message = Message(
            conversation_id=conversation_id,
            role=role,
            content=content,
            tool_calls=tool_calls,
            tool_call_id=tool_call_id,
        )
        session.add(message)
    return message.id


async def list_messages(conversation_id: int) -> list[Message]:
    statement = select(Message).where(Message.conversation_id == conversation_id).order_by(Message.id)
    async with base.async_session() as session:
        return list(await session.scalars(statement))


async def search_faq(keyword: str) -> list[Faq]:
    statement = select(Faq).where(Faq.question.contains(keyword, autoescape=True)).order_by(Faq.id)
    async with base.async_session() as session:
        return list(await session.scalars(statement))


async def create_ticket(conversation_id: int, description: str, ticket_type: str) -> str:
    ticket_no = f"T{uuid4().hex[:31]}"
    async with base.async_session.begin() as session:
        # Lock the parent before inserting the child so parallel tickets for one
        # conversation acquire their foreign-key and update locks in one order.
        await session.execute(
            update(Conversation)
            .where(Conversation.id == conversation_id)
            .values(status="已转人工")
        )
        session.add(Ticket(
            ticket_no=ticket_no,
            conversation_id=conversation_id,
            description=description,
            ticket_type=ticket_type,
        ))
    return ticket_no


async def list_chunk_pairs() -> list[tuple[str, str]]:
    async with base.async_session() as session:
        rows = await session.execute(select(KnowledgeChunk.questions, KnowledgeChunk.answer))
        return [(question, answer) for question, answer in rows]


async def list_recent_chunks(limit: int = 12) -> list[KnowledgeChunk]:
    async with base.async_session() as session:
        return list(await session.scalars(select(KnowledgeChunk).order_by(KnowledgeChunk.id.desc()).limit(limit)))


async def knowledge_stats() -> dict[str, int]:
    chunk = KnowledgeChunk
    statement = select(
        func.count().label("total"),
        func.count(case((chunk.vectorize_status == "pending", 1))).label("pending"),
        func.count(case((chunk.vectorize_status == "done", 1))).label("done"),
        func.count(case((chunk.is_key_clause.is_(True), 1))).label("key_clauses"),
    ).select_from(chunk)
    async with base.async_session() as session:
        return dict((await session.execute(statement)).mappings().one())


async def list_pending_chunks(limit: int) -> list[KnowledgeChunk]:
    statement = (
        select(KnowledgeChunk).where(KnowledgeChunk.vectorize_status == "pending")
        .order_by(KnowledgeChunk.id).limit(limit)
    )
    async with base.async_session() as session:
        return list(await session.scalars(statement))


async def mark_vectorized(ids: list[int]) -> None:
    async with base.async_session.begin() as session:
        await session.execute(
            update(KnowledgeChunk).where(KnowledgeChunk.id.in_(ids))
            .values(vectorize_status="done", vector_id=cast(KnowledgeChunk.id, String(64)))
        )


async def mark_all_pending() -> None:
    async with base.async_session.begin() as session:
        await session.execute(update(KnowledgeChunk).values(vectorize_status="pending", vector_id=None))


async def clear_knowledge() -> None:
    async with base.async_session.begin() as session:
        await session.execute(delete(QaExtractionStaging))
        await session.execute(delete(KnowledgeChunk))


async def staging_stats() -> dict[str, int]:
    row = QaExtractionStaging
    statement = select(
        func.count(func.distinct(row.batch_no)).label("batches"),
        func.count(case((row.status == "extracted", 1))).label("extracted"),
        func.count(case((row.status == "kept", 1))).label("kept"),
        func.count(case((row.status == "discarded", 1))).label("discarded"),
    ).select_from(row)
    async with base.async_session() as session:
        return dict((await session.execute(statement)).mappings().one())


async def list_staging(after_id: int, limit: int, status: str | None = None) -> list[QaExtractionStaging]:
    statement = select(QaExtractionStaging).where(QaExtractionStaging.id > after_id)
    if status is not None:
        statement = statement.where(QaExtractionStaging.status == status)
    async with base.async_session() as session:
        return list(await session.scalars(statement.order_by(QaExtractionStaging.id).limit(limit)))


async def conversation_snapshot() -> tuple[int, int]:
    async with base.async_session() as session:
        last_conversation = await session.scalar(select(func.max(Conversation.id)))
        last_message = await session.scalar(select(func.max(Message.id)))
    return last_conversation or 0, last_message or 0


async def conversation_batch(
    after_id: int, last_conversation: int, last_message: int, limit: int,
) -> dict[int, list[tuple[str, str]]]:
    conversation_ids = (
        select(Conversation.id).where(Conversation.id.between(after_id + 1, last_conversation))
        .order_by(Conversation.id).limit(limit)
    )
    async with base.async_session() as session:
        batch = {conversation_id: [] for conversation_id in await session.scalars(conversation_ids)}
        if batch:
            # Keep the latest messages of each conversation, then restore chronological order.
            ranked = (
                select(
                    Message.id, Message.conversation_id, Message.role,
                    func.left(Message.content, 2000).label("content"),
                    func.row_number().over(
                        partition_by=Message.conversation_id, order_by=Message.id.desc()
                    ).label("position"),
                ).where(
                    Message.conversation_id.in_(batch), Message.id <= last_message,
                    Message.role.in_(("user", "assistant")), Message.content.is_not(None),
                    func.length(func.trim(Message.content)) > 0,
                ).subquery()
            )
            statement = (
                select(ranked.c.conversation_id, ranked.c.role, ranked.c.content)
                .where(ranked.c.position <= 12).order_by(ranked.c.id)
            )
            for conversation_id, role, content in await session.execute(statement):
                batch[conversation_id].append((role, content))
    return batch
