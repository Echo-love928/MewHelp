from asyncio import Lock
from weakref import WeakValueDictionary

from langchain_core.messages import BaseMessage
from langchain_core.messages.utils import count_tokens_approximately, trim_messages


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
