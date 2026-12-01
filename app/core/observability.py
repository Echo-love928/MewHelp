import logging
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

from app.config import settings

logger = logging.getLogger(__name__)
CHAT_TAG = "mewhelp-chat"
_turn_trace: ContextVar[dict[str, str] | None] = ContextVar("mewhelp_turn_trace", default=None)


def configured() -> bool:
    return bool(settings.langfuse_public_key.strip() and settings.langfuse_base_url.strip()
                and settings.langfuse_secret_key.get_secret_value().strip())


@lru_cache(maxsize=1)
def _client(public_key: str, secret_key: str, base_url: str):
    from langfuse import Langfuse

    return Langfuse(public_key=public_key, secret_key=secret_key, base_url=base_url, timeout=15)


def get_langfuse():
    if not configured():
        return None
    return _client(settings.langfuse_public_key.strip(), settings.langfuse_secret_key.get_secret_value().strip(),
                   settings.langfuse_base_url.strip())


def graph_callback():
    if not configured():
        return None
    try:
        from langfuse.langchain import CallbackHandler

        class IntentCallback(CallbackHandler):
            # LangGraph executes nodes in separate tasks. Tag the callback's actual root span.
            def on_chain_end(self, outputs, *, run_id, parent_run_id=None, **kwargs):
                try:
                    span = self.runs.get(parent_run_id or run_id)
                    if isinstance(outputs, dict) and outputs.get("intent") and "intent_confidence" in outputs:
                        if span is not None:
                            intent = outputs["intent"]
                            span.update_trace(metadata={"intent": intent, "intent_confidence": outputs["intent_confidence"]},
                                              tags=[CHAT_TAG, f"intent:{intent}"])
                    captured = _turn_trace.get()
                    if parent_run_id is None and span is not None and captured is not None:
                        captured.update(trace_id=span.trace_id, parent_span_id=span.id)
                except Exception as exc:
                    logger.warning("Langfuse 意图标记失败（%s）", type(exc).__name__)
                super().on_chain_end(outputs, run_id=run_id, parent_run_id=parent_run_id, **kwargs)

        get_langfuse()
        return IntentCallback(public_key=settings.langfuse_public_key.strip())
    except Exception as exc:
        logger.warning("Langfuse 回调初始化失败（%s）", type(exc).__name__)
        return None


def turn_metadata(conversation_id: int, intent: str = "", confidence: float = 0.0) -> dict:
    metadata = {"langfuse_session_id": str(conversation_id), "langfuse_tags": [CHAT_TAG]}
    if intent:
        metadata.update(intent=intent, intent_confidence=confidence)
        metadata["langfuse_tags"].append(f"intent:{intent}")
    return metadata


@contextmanager
def capture_turn_trace():
    if not configured():
        yield
        return
    # Child tasks share the holder even though they have their own ContextVar bindings.
    token = _turn_trace.set({})
    try:
        yield
    finally:
        _turn_trace.reset(token)


def background_callbacks() -> list:
    trace_context = _turn_trace.get()
    if not trace_context:
        return []
    try:
        from langfuse.langchain import CallbackHandler

        return [CallbackHandler(public_key=settings.langfuse_public_key.strip(), trace_context=trace_context)]
    except Exception as exc:
        logger.warning("Langfuse 摘要回调初始化失败（%s）", type(exc).__name__)
        return []
