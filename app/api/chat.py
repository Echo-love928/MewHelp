import json
import logging
from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from starlette.types import Receive, Scope, Send

from app.config import settings
from app.core.llm import get_chat_model
from app.core.memory import SessionStore, trim_history
from app.core.prompts import CUSTOMER_SERVICE_PROMPT
from app.schemas.chat import ChatRequest

logger = logging.getLogger(__name__)
router = APIRouter()
store = SessionStore()


class EventStreamResponse(StreamingResponse):
    media_type = "text/event-stream"

    def __init__(self, events: AsyncGenerator[str, None], status_code: int = 200):
        self._events = events
        super().__init__(
            events,
            status_code=status_code,
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Close the generator even if the socket fails while sending a frame.
        async with aclosing(self._events):
            await super().__call__(scope, receive, send)


def get_model() -> BaseChatModel:
    return get_chat_model(streaming=True)


@router.post("/api/chat", response_class=EventStreamResponse)
async def chat(
    req: ChatRequest, model: Annotated[BaseChatModel, Depends(get_model)]
) -> EventStreamResponse:
    user_message = HumanMessage(req.message)
    budget = settings.token_budget
    if not trim_history([user_message], max_tokens=budget):
        raise HTTPException(status_code=422, detail="本轮消息超过 token 预算，请缩短后重试")

    async def event_stream() -> AsyncGenerator[str, None]:
        chunks: list[str] = []
        try:
            async with store.turn_lock(req.session_id):
                history = [*store.get(req.session_id), user_message]
                history = trim_history(history, max_tokens=budget)
                messages = CUSTOMER_SERVICE_PROMPT.format_messages(history=history)
                async with aclosing(model.astream(messages)) as model_stream:
                    async for chunk in model_stream:
                        text = chunk.text
                        if text:
                            chunks.append(text)
                            yield f"data: {json.dumps({'delta': text}, ensure_ascii=False)}\n\n"
                if not chunks:
                    raise ValueError("Empty model response")
                store.append(req.session_id, user_message, AIMessage("".join(chunks)))
        except Exception as exc:
            logger.warning("上游流式对话失败（%s）", type(exc).__name__)
            yield 'event: error\ndata: {"message": "上游模型暂时不可用，请稍后重试"}\n\n'
            return

        yield "data: [DONE]\n\n"

    return EventStreamResponse(event_stream())
