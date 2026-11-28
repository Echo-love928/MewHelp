from asyncio import Lock
from math import ceil
from weakref import WeakValueDictionary

from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately, trim_messages

from app.config import settings
from app.core import budget


class SessionStore:
    """单进程内存会话存储。"""

    def __init__(self) -> None:
        self._sessions: dict[str, list[BaseMessage]] = {}
        self._locks: WeakValueDictionary[str, Lock] = WeakValueDictionary()

    def get(self, session_id: str) -> list[BaseMessage]:
        return self._sessions.get(session_id, []).copy()

    def append(self, session_id: str, *messages: BaseMessage) -> None:
        self._sessions.setdefault(session_id, []).extend(messages)

    def turn_lock(self, session_id: str) -> Lock:
        # Active requests retain the lock. Idle sessions only keep their history.
        return self._locks.setdefault(session_id, Lock())


def trim_history(messages: list[BaseMessage], max_tokens: int) -> list[BaseMessage]:
    return trim_messages(
        messages,
        strategy="last",
        token_counter=count_tokens_approximately,
        max_tokens=max_tokens,
        start_on="human",
        allow_partial=False,
    )


def chars_to_tokens(text: str) -> int:
    return ceil(len(text) / settings.zh_chars_per_token)


def count_tokens(messages: list[AnyMessage]) -> int:
    return count_tokens_approximately(messages, chars_per_token=settings.zh_chars_per_token)


def window_budget() -> int:
    return settings.context_window_max_tokens or budget.compute().sliding


def compress_reply(text: str, keep_chars: int | None = None) -> str:
    limit = settings.layer2_reply_keep_chars if keep_chars is None else keep_chars
    return text if len(text) <= limit else f"{text[:limit]}…(略)"


def compress_tool_result(name: str, content: str) -> str:
    if chars_to_tokens(content) <= settings.layer2_tool_keep_tokens:
        return content
    return f"(已调用 {name},结果从略)"


def to_layer2(messages: list[AnyMessage]) -> list[AnyMessage]:
    result = []
    for message in messages:
        if isinstance(message, AIMessage):
            text = compress_reply(message.text)
            if text != message.text:
                message = message.model_copy(update={"content": text})
        elif isinstance(message, ToolMessage):
            text = compress_tool_result(message.name or "工具", message.text)
            if text != message.text:
                message = message.model_copy(update={"content": text})
        result.append(message)
    return result


def _human_anchors(messages: list[AnyMessage]) -> list[tuple[int, int]]:
    anchors = []
    for index, message in enumerate(messages):
        message_id = message.id or ""
        if isinstance(message, HumanMessage) and message_id.startswith("db-"):
            suffix = message_id[3:]
            if suffix.isascii() and suffix.isdecimal():
                anchors.append((index, int(suffix)))
    return anchors


def _layers(messages: list[AnyMessage], summary_upto: int, layer1_from: int) -> tuple[list, list]:
    anchors = _human_anchors(messages)
    start = next((index for index, msg_id in anchors if summary_upto and msg_id > summary_upto), 0)
    split = next((index for index, msg_id in anchors
                  if index >= start and layer1_from and msg_id > layer1_from), start)
    return messages[start:split], messages[split:]


def build_window(
    messages: list[AnyMessage], summary_upto_msg_id: int = 0, layer1_from_msg_id: int = 0,
    max_tokens: int | None = None,
) -> list[AnyMessage]:
    layer2, layer1 = _layers(messages, summary_upto_msg_id, layer1_from_msg_id)
    window = [*to_layer2(layer2), *layer1]
    trimmed = trim_messages(
        window, strategy="last", token_counter=count_tokens, start_on="human",
        max_tokens=window_budget() if max_tokens is None else max_tokens,
    )
    if trimmed or not window:
        return trimmed
    # Even an undersized window must preserve the newest user turn.
    latest = next((i for i in reversed(range(len(window))) if isinstance(window[i], HumanMessage)), None)
    return window[latest:] if latest is not None else []


def layer_tokens(messages: list[AnyMessage], summary_upto: int, layer1_from: int) -> tuple[int, int]:
    layer2, layer1 = _layers(messages, summary_upto, layer1_from)
    return count_tokens(to_layer2(layer2)), count_tokens(layer1)


def next_layer1_from(messages: list[AnyMessage], summary_upto: int, layer1_budget: int) -> int:
    anchors = [(i, msg_id) for i, msg_id in _human_anchors(messages) if msg_id > summary_upto]
    if not anchors:
        return summary_upto
    retained_index, retained_id = anchors[-1]
    end = len(messages)
    total = 0
    for index, msg_id in reversed(anchors):
        total += count_tokens(messages[index:end])
        if total > layer1_budget:
            break
        retained_index, retained_id = index, msg_id
        end = index
    if retained_index == 0:
        return summary_upto
    # Close the last demoted turn at its persisted assistant reply when available.
    preceding = messages[retained_index - 1]
    return max(summary_upto, preceding.response_metadata.get("db_msg_id") or retained_id - 1)


def summary_line(summary: str) -> str:
    return f"(早前对话摘要:{summary.strip()})" if summary.strip() else ""


def summary_system(summary: str) -> SystemMessage | None:
    return SystemMessage(f"早前对话摘要：\n{summary.strip()}") if summary.strip() else None
