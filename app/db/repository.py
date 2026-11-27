from typing import Any
from uuid import uuid4

from sqlalchemy import String, case, cast, delete, func, select, update

from app.db import base
from app.db.models import Conversation, Faq, KnowledgeChunk, Message, QaExtractionStaging, Ticket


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
