from typing import Any
from uuid import NAMESPACE_URL, uuid4, uuid5

from sqlalchemy import String, case, cast, delete, func, or_, select, update
from sqlalchemy.dialects.mysql import insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import IntegrityError

from app.config import settings
from app.core.taxonomy import TOPIC_CLASSES
from app.db import base
from app.db.models import (
    FAITH_STATUSES, REVIEW_STATUSES, Conversation, ConversationSummary, EvalRun, FaithCase, Faq,
    KnowledgeChunk, LowConfidenceQuestion, Message, QaExtractionStaging, ReviewQueue, Ticket, ToolAuditLog,
    TopicClassification,
)


async def insert_tool_audit(
    conversation_id: int | None,
    tool_call_id: str | None,
    tool_name: str,
    tool_source: str,
    mcp_server: str | None,
    arguments: dict | None,
    result_summary: str | None,
    status: str,
    error_message: str | None,
    retry_count: int,
    duration_ms: int | None,
) -> None:
    async with base.async_session.begin() as session:
        session.add(ToolAuditLog(
            conversation_id=conversation_id, tool_call_id=tool_call_id, tool_name=tool_name,
            tool_source=tool_source, mcp_server=mcp_server, arguments=arguments,
            result_summary=result_summary, status=status, error_message=error_message,
            retry_count=retry_count, duration_ms=duration_ms,
        ))


async def insert_low_confidence(conversation_id: int | None, raw_question: str,
                                source: str, reason: str | None,
                                retrieved_chunks: list[dict] | None = None) -> int:
    async with base.async_session.begin() as session:
        row = LowConfidenceQuestion(conversation_id=conversation_id, raw_question=raw_question,
                                    source=source, reason=reason, retrieved_chunks=retrieved_chunks)
        session.add(row)
    return row.id


async def fetch_unmatched_low_conf(limit: int) -> list[LowConfidenceQuestion]:
    async with base.async_session() as session:
        return list(await session.scalars(select(LowConfidenceQuestion).where(
            LowConfidenceQuestion.matched_review_id.is_(None),
        ).order_by(LowConfidenceQuestion.id).limit(limit)))


async def count_unmatched_low_conf() -> int:
    async with base.async_session() as session:
        return await session.scalar(select(func.count()).select_from(LowConfidenceQuestion).where(
            LowConfidenceQuestion.matched_review_id.is_(None),
        ))


def _pool_texts():
    return (
        select(LowConfidenceQuestion.id, LowConfidenceQuestion.raw_question, ReviewQueue.normalized_question)
        .outerjoin(ReviewQueue, LowConfidenceQuestion.matched_review_id == ReviewQueue.id)
        .order_by(LowConfidenceQuestion.id)
    )


async def list_pool_texts() -> list[dict]:
    async with base.async_session() as session:
        rows = (await session.execute(_pool_texts())).all()
    return [{"question_id": qid, "text": normalized or raw} for qid, raw, normalized in rows]


async def list_unclassified_questions(limit: int | None = None) -> list[dict]:
    stmt = (
        _pool_texts().outerjoin(TopicClassification, TopicClassification.question_id == LowConfidenceQuestion.id)
        .where(TopicClassification.id.is_(None), func.trim(ReviewQueue.normalized_question) != "")
        .limit(limit)
    )
    async with base.async_session() as session:
        rows = (await session.execute(stmt)).all()
    return [{"question_id": qid, "text": normalized} for qid, _, normalized in rows if normalized.strip()]


async def insert_topic_classifications(rows: list[dict]) -> int:
    """Skip duplicate question IDs while surfacing unrelated database errors."""
    if not rows:
        return 0
    async with base.async_session.begin() as session:
        if session.get_bind().dialect.name == "sqlite":
            inserted = 0
            for offset in range(0, len(rows), 300):
                stmt = (sqlite_insert(TopicClassification).values(rows[offset:offset + 300])
                        .on_conflict_do_nothing(index_elements=["question_id"])
                        .returning(TopicClassification.id))
                inserted += len((await session.scalars(stmt)).all())
            return inserted
        inserted = 0
        for row in rows:
            try:
                async with session.begin_nested():
                    session.add(TopicClassification(**row))
                    await session.flush()
            except IntegrityError as exc:
                if exc.orig.args[0] != 1062:
                    raise
            else:
                inserted += 1
        return inserted


async def _classified_questions():
    stmt = (
        select(TopicClassification, LowConfidenceQuestion, ReviewQueue)
        .join(LowConfidenceQuestion, TopicClassification.question_id == LowConfidenceQuestion.id)
        .outerjoin(ReviewQueue, LowConfidenceQuestion.matched_review_id == ReviewQueue.id)
        .order_by(TopicClassification.classified_at.desc(), TopicClassification.id.desc())
    )
    async with base.async_session() as session:
        return (await session.execute(stmt)).all()


async def topic_distribution(samples_per_class: int = 3) -> dict:
    rows = await _classified_questions()
    classes = {name: {"label": name, "count": 0, "samples": []} for name in TOPIC_CLASSES}
    for item, question, review in rows:
        text = review.normalized_question if review and review.normalized_question else question.raw_question
        for label in dict.fromkeys(item.labels):
            if label in classes:
                entry = classes[label]
                entry["count"] += 1
                if len(entry["samples"]) < samples_per_class and text not in entry["samples"]:
                    entry["samples"].append(text)
    return {"total": len(rows), "latest": rows[0][0].classified_at.isoformat() if rows else None,
            "classes": list(classes.values())}


async def topic_questions(label: str, page: int, size: int) -> dict:
    rows = [row for row in await _classified_questions() if label in row[0].labels]
    offset = (page - 1) * size
    items = []
    for item, question, review in rows[offset:offset + size]:
        normalized_text = review.normalized_question if review else None
        items.append({
            "question_id": question.id, "text": normalized_text or question.raw_question,
            "normalized": bool(normalized_text), "raw_question": question.raw_question,
            "labels": item.labels, "source": question.source,
            "occurrence_count": review.occurrence_count if review else 1,
            "review_status": review.review_status if review else None, "created_at": question.created_at,
            "classified_at": item.classified_at,
        })
    return {"label": label, "total": len(rows), "page": page, "pages": max(1, (len(rows) + size - 1) // size),
            "size": size, "items": items}


async def list_review_candidates(limit: int) -> list[ReviewQueue]:
    async with base.async_session() as session:
        return list(await session.scalars(select(ReviewQueue).order_by(
            ReviewQueue.updated_at.desc(), ReviewQueue.id.desc(),
        ).limit(limit)))


async def match_review_item(lcq_id: int, question: str, answer: str, match_id: int | None) -> str | None:
    """Commit the queue change and processing cursor together."""
    async with base.async_session.begin() as session:
        pooled = await session.get(LowConfidenceQuestion, lcq_id, with_for_update=True)
        if pooled is None or pooled.matched_review_id is not None:
            return None
        if match_id is None:
            item = ReviewQueue(normalized_question=question, ai_suggested_answer=answer)
            session.add(item)
            await session.flush()
            match_id = item.id
            outcome = "created"
        else:
            result = await session.execute(update(ReviewQueue).where(ReviewQueue.id == match_id).values(
                occurrence_count=ReviewQueue.occurrence_count + 1,
            ))
            if result.rowcount != 1:
                raise ValueError(f"审核候选 {match_id} 已不存在")
            outcome = "merged"
        pooled.matched_review_id = match_id
    return outcome


async def list_review_queue(status: str | None) -> tuple[list[ReviewQueue], dict[str, int]]:
    async with base.async_session() as session:
        counts = await _review_counts(session)
        statement = select(ReviewQueue).order_by(ReviewQueue.occurrence_count.desc(), ReviewQueue.id)
        if status is not None:
            statement = statement.where(ReviewQueue.review_status == status)
        return list(await session.scalars(statement)), counts


async def _review_counts(session) -> dict[str, int]:
    grouped = await session.execute(select(ReviewQueue.review_status, func.count()).group_by(ReviewQueue.review_status))
    return dict.fromkeys(REVIEW_STATUSES, 0) | dict(grouped.all())


async def review_counts() -> dict[str, int]:
    async with base.async_session() as session:
        return await _review_counts(session)


async def get_review_detail(review_id: int) -> tuple[ReviewQueue | None, list[LowConfidenceQuestion]]:
    async with base.async_session() as session:
        item = await session.get(ReviewQueue, review_id)
        if item is None:
            return None, []
        questions = await session.scalars(select(LowConfidenceQuestion).where(
            LowConfidenceQuestion.matched_review_id == review_id,
        ).order_by(LowConfidenceQuestion.id.desc()))
        return item, list(questions)


async def insert_eval_run(triggered_by: str, dataset_size: int, metrics: dict) -> int:
    async with base.async_session.begin() as session:
        row = EvalRun(triggered_by=triggered_by, dataset_size=dataset_size, metrics=metrics)
        session.add(row)
    return row.id


async def list_eval_runs(limit: int) -> list[EvalRun]:
    async with base.async_session() as session:
        return list(await session.scalars(select(EvalRun).order_by(
            EvalRun.created_at.desc(), EvalRun.id.desc(),
        ).limit(limit)))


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


async def count_messages_after(conversation_id: int, after_id: int | None) -> int:
    statement = select(func.count(Message.id)).where(
        Message.conversation_id == conversation_id, Message.id > (after_id or 0),
    )
    async with base.async_session() as session:
        return await session.scalar(statement)


async def list_dialog_messages(
    conversation_id: int, *, after_id: int = 0, upto_id: int | None = None,
) -> list[Message]:
    statement = select(Message).where(
        Message.conversation_id == conversation_id, Message.role.in_(("user", "assistant")),
        Message.id > after_id, Message.content.is_not(None),
        or_(Message.tool_calls.is_(None), func.json_length(Message.tool_calls) == 0),
    ).order_by(Message.id)
    if upto_id is not None:
        statement = statement.where(Message.id <= upto_id)
    async with base.async_session() as session:
        return list(await session.scalars(statement))


async def update_conversation_summary(cid: int, summary: str, upto_msg_id: int) -> None:
    async with base.async_session.begin() as session:
        await session.execute(update(Conversation).where(
            Conversation.id == cid, func.coalesce(Conversation.summary_upto_msg_id, 0) <= upto_msg_id,
        ).values(summary=summary, summary_upto_msg_id=upto_msg_id))


async def update_layer1_from(cid: int, msg_id: int) -> None:
    async with base.async_session.begin() as session:
        await session.execute(update(Conversation).where(
            Conversation.id == cid, func.coalesce(Conversation.layer1_from_msg_id, 0) < msg_id,
        ).values(layer1_from_msg_id=msg_id))


def _summary_segments(cid: int, limit: int | None):
    statement = select(ConversationSummary.content).where(ConversationSummary.conversation_id == cid)
    if limit is None:
        return statement.order_by(ConversationSummary.seq)
    return statement.order_by(ConversationSummary.seq.desc()).limit(limit)


async def append_summary_segment(cid: int, from_msg_id: int, upto_msg_id: int, content: str) -> int:
    if not 0 < from_msg_id <= upto_msg_id:
        raise ValueError("无效的摘要区间")
    async with base.async_session.begin() as session:
        # Serialize segment numbering and projection updates across workers.
        conversation = await session.get(Conversation, cid, with_for_update=True)
        if conversation is None:
            raise ValueError("会话不存在")
        segment = ConversationSummary
        if from_msg_id <= (conversation.summary_upto_msg_id or 0):
            existing = await session.scalar(select(segment.seq).where(
                segment.conversation_id == cid, segment.from_msg_id == from_msg_id,
                segment.upto_msg_id == upto_msg_id,
            ))
            if existing is not None:
                return existing
            raise ValueError("摘要区间与已归档历史重叠")
        last_seq = await session.scalar(select(func.max(segment.seq)).where(segment.conversation_id == cid))
        seq = (last_seq or 0) + 1
        session.add(segment(
            conversation_id=cid, seq=seq, from_msg_id=from_msg_id, upto_msg_id=upto_msg_id, content=content,
        ))
        await session.flush()
        parts = list(await session.scalars(_summary_segments(cid, settings.summary_inject_segments)))
        conversation.summary = "\n\n".join(part for part in reversed(parts) if part)
        conversation.summary_upto_msg_id = upto_msg_id
    return seq


async def list_summary_segments(cid: int, limit: int | None = None) -> list[str]:
    async with base.async_session() as session:
        parts = list(await session.scalars(_summary_segments(cid, limit)))
    return parts if limit is None else parts[::-1]


async def list_conversations(user_id: str, limit: int = 50) -> list[dict]:
    preview = select(func.left(Message.content, 80)).where(
        Message.conversation_id == Conversation.id, Message.role == "user",
        Message.content.is_not(None),
    ).order_by(Message.id).limit(1).scalar_subquery()
    statement = select(
        Conversation.id, Conversation.status, Conversation.created_at, Conversation.updated_at,
        func.coalesce(preview, "").label("preview"),
        (func.coalesce(Conversation.summary_upto_msg_id, 0) > 0).label("has_summary"),
    ).where(Conversation.user_id.collate("utf8mb4_bin") == user_id).order_by(Conversation.id.desc()).limit(limit)
    async with base.async_session() as session:
        return [dict(row) for row in (await session.execute(statement)).mappings()]


async def search_faq(keyword: str) -> list[Faq]:
    statement = select(Faq).where(Faq.question.contains(keyword, autoescape=True)).order_by(Faq.id)
    async with base.async_session() as session:
        return list(await session.scalars(statement))


async def create_ticket(conversation_id: int, description: str, ticket_type: str, *,
                        tool_call_id: str | None = None) -> str:
    # A disconnected stream may replay the confirmed node. Use the same ticket number for that call.
    ticket_id = uuid5(NAMESPACE_URL, f"mewhelp:ticket:{conversation_id}:{tool_call_id}") if tool_call_id else uuid4()
    ticket_no = f"T{ticket_id.hex[:31]}"
    values = dict(ticket_no=ticket_no, conversation_id=conversation_id, description=description, ticket_type=ticket_type)
    async with base.async_session.begin() as session:
        if tool_call_id:
            statement = insert(Ticket).values(**values)
            await session.execute(statement.on_duplicate_key_update(ticket_no=Ticket.ticket_no))
        else:
            session.add(Ticket(**values))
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
