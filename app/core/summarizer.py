import asyncio
import json
import logging

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field

from app.config import settings
from app.core.observability import background_callbacks
from app.core.llm import get_chat_model
from app.core.memory import window_budget
from app.core.prompts import SUMMARY_PROMPT, SUMMARY_SYSTEM
from app.db import repository

logger = logging.getLogger("uvicorn.error.ch07.summarizer")
_tasks: dict[int, asyncio.Task[None]] = {}


class SummaryOutput(BaseModel, extra="forbid", strict=True):
    summary: str = Field(max_length=250)


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("摘要 JSON 含重复字段")
    return result


async def summarize_dialog(old_summary: str, dialog: str) -> str:
    model = get_chat_model(temperature=0, summary=True)
    response = await model.bind(response_format={"type": "json_object"}).ainvoke([
        SystemMessage(SUMMARY_SYSTEM),
        HumanMessage(SUMMARY_PROMPT.format(old_summary=old_summary, dialog=dialog)),
    ])
    result = SummaryOutput.model_validate(json.loads(response.text, object_pairs_hook=_unique_keys))
    return result.summary.strip()


async def run_summary(conversation_id: int, expected_upto: int | None = None) -> None:
    conversation = await repository.get_conversation(conversation_id)
    if conversation is None:
        return
    upto = conversation.summary_upto_msg_id or 0
    boundary = conversation.layer1_from_msg_id or 0
    if boundary <= upto or (expected_upto is not None and expected_upto != upto):
        return
    rows = await repository.list_dialog_messages(conversation_id, after_id=upto, upto_id=boundary)
    if not rows:
        return
    dialog = "\n".join(f"{row.role}: {row.content}" for row in rows)
    summary = await summarize_dialog(conversation.summary or "", dialog)
    seq = await repository.append_summary_segment(conversation_id, rows[0].id, rows[-1].id, summary)
    logger.info("summary done conv=%s seq=%s upto=%s", conversation_id, seq, rows[-1].id)


def _should_summarize(layer2_tokens: int) -> bool:
    sliding = window_budget()
    return layer2_tokens > sliding - int(sliding * settings.layer1_ratio)


def _summary_finished(cid: int, task: asyncio.Task[None]) -> None:
    if _tasks.get(cid) is task:
        del _tasks[cid]
    if not task.cancelled() and (error := task.exception()) is not None:
        logger.warning("summary failed conv=%s error=%s", cid, type(error).__name__)


def maybe_schedule_summary(conversation_id: int, layer2_tokens: int, summary_upto: int) -> None:
    try:
        if conversation_id in _tasks or not _should_summarize(layer2_tokens):
            return
        callbacks = background_callbacks()
        if callbacks:
            async def summarize_turn(_):
                await run_summary(conversation_id, summary_upto)

            chain = RunnableLambda(summarize_turn, name="conversation_summary")
            work = chain.ainvoke(None, config={"callbacks": callbacks})
        else:
            work = run_summary(conversation_id, summary_upto)
        task = asyncio.create_task(work)
        _tasks[conversation_id] = task
        task.add_done_callback(lambda done: _summary_finished(conversation_id, done))
        logger.info("summary trigger conv=%s layer2_tokens=%s", conversation_id, layer2_tokens)
    except Exception:
        logger.exception("summary scheduling failed conv=%s", conversation_id)


async def cancel_pending_summaries() -> None:
    tasks = list(_tasks.values())
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
