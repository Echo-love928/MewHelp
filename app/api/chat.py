import json
import logging
from collections.abc import AsyncGenerator
from contextlib import aclosing
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage
from sqlalchemy.exc import SQLAlchemyError
from starlette.types import Receive, Scope, Send

from app.config import settings
from app.core.memory import count_tokens, trim_history
from app.graph import runtime
from app.schemas.chat import ChatRequest

logger = logging.getLogger(__name__)
router = APIRouter()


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


def validate_token_budget(message: str) -> None:
    messages = [HumanMessage(message)]
    if (count_tokens(messages) > settings.max_user_input_tokens
            or not trim_history(messages, max_tokens=settings.token_budget)):
        raise HTTPException(status_code=422, detail="本轮消息超过 token 预算，请缩短后重试")


def _frame(data: dict, event: str | None = None) -> str:
    prefix = f"event: {event}\n" if event else ""
    return f"{prefix}data: {json.dumps(data, ensure_ascii=False)}\n\n"


def graph_event_response(source: AsyncGenerator[dict, None]) -> EventStreamResponse:
    async def event_stream() -> AsyncGenerator[str, None]:
        try:
            async with aclosing(source) as events:
                async for event in events:
                    kind = event["type"]
                    if kind == "delta":
                        yield _frame({"delta": event["text"]})
                    elif kind == "tool":
                        yield _frame({"event": "tool", "name": event["name"]})
                    elif kind in ("citations", "actions"):
                        yield _frame({"event": kind, "items": event["items"]})
                    elif kind == "interrupt":
                        yield _frame({"event": kind, "kind": event["kind"], "orders": event["orders"],
                                      "conversation_id": event["conversation_id"]}, "interrupt")
                    elif kind == "done":
                        yield _frame({"event": "done", "conversation_id": event["conversation_id"]})
        except runtime.ConversationNotFound:
            yield _frame({"message": "会话不存在，请开始新对话"}, "error")
            return
        except runtime.InvalidOrderSelection as exc:
            yield _frame({"message": str(exc)}, "error")
            return
        except SQLAlchemyError as exc:
            logger.warning("数据库错误（%s）", type(exc).__name__)
            yield _frame({"message": "数据库暂时不可用，请稍后重试"}, "error")
            return
        except Exception as exc:
            logger.warning("上游流式对话失败（%s）", type(exc).__name__)
            yield _frame({"message": "上游模型暂时不可用，请稍后重试"}, "error")
            return

        yield "data: [DONE]\n\n"

    return EventStreamResponse(event_stream())


@router.post("/api/chat", response_class=EventStreamResponse)
async def chat(req: ChatRequest) -> EventStreamResponse:
    validate_token_budget(req.message)
    return graph_event_response(runtime.stream_turn(req.user_id, req.message, req.conversation_id))
