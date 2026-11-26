from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.messages.utils import count_tokens_approximately

from app.core.memory import SessionStore, trim_history


def test_store_get_unknown_session_returns_empty():
    assert SessionStore().get("unknown") == []


def test_store_isolates_sessions_and_returns_snapshots():
    store = SessionStore()
    store.append("a", HumanMessage("你好"), AIMessage("您好"))
    store.append("b", HumanMessage("在吗"))
    snapshot = store.get("a")
    snapshot.clear()

    assert [message.content for message in store.get("a")] == ["你好", "您好"]
    assert [message.content for message in store.get("b")] == ["在吗"]


def test_trim_preserves_recent_complete_turns_within_budget():
    messages = []
    for index in range(20):
        messages.extend(
            [HumanMessage(f"问题{index}：" + "喵" * 50), AIMessage(f"回答{index}：" + "喵" * 50)]
        )
    messages.append(HumanMessage("本轮问题"))

    trimmed = trim_history(messages, max_tokens=100)

    assert 1 < len(trimmed) < len(messages)
    assert trimmed == messages[-len(trimmed):]
    assert [message.type for message in trimmed[:-1]] == ["human", "ai"] * (len(trimmed) // 2)
    assert count_tokens_approximately(trimmed) <= 100


def test_trim_preserves_short_history():
    messages = [HumanMessage("你好"), AIMessage("您好")]
    assert trim_history(messages, max_tokens=2000) == messages
