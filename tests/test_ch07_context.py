import asyncio
import logging

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.config import settings
from app.core import budget, memory, summarizer
from app.core.prompts import AGENT_SYSTEM
from app.graph import nodes, runtime


def human(msg_id: int, text: str) -> HumanMessage:
    return HumanMessage(text, id=f"db-{msg_id}")


def test_window_compresses_whole_turns_and_preserves_tool_exchange(monkeypatch):
    monkeypatch.setattr(settings, "layer2_reply_keep_chars", 4)
    monkeypatch.setattr(settings, "layer2_tool_keep_tokens", 5)
    call = {"name": "query_order", "args": {"order_id": "1001"}, "id": "c1"}
    reply = AIMessage("已经查询订单", tool_calls=[call])
    tool = ToolMessage("查询结果" * 12, name="query_order", tool_call_id="c1")
    short = ToolMessage("已签收", name="query_order", tool_call_id="c2")
    lines = [human(10, "已摘要的问题"), AIMessage("已摘要答复"), human(20, "保留原话"),
             reply, tool, AIMessage("原始长答复"), human(30, "最近原话"), AIMessage("最近仍保留原文")]

    window = memory.build_window(lines, 11, 25, max_tokens=500)
    assert [message.text for message in window] == [
        "保留原话", "已经查询…(略)", "(已调用 query_order,结果从略)", "原始长答…(略)", "最近原话", "最近仍保留原文",
    ]
    assert window[1].tool_calls == reply.tool_calls
    assert window[2].tool_call_id == "c1"
    assert memory.to_layer2([short]) == [short]
    assert lines[4].text == "查询结果" * 12
    assert memory.layer_tokens(lines, 11, 25) == (memory.count_tokens(window[:4]), memory.count_tokens(window[4:]))
    assert memory.build_window(lines, 11, max_tokens=500) == lines[2:]
    assert memory.build_window(lines, 11, 25, max_tokens=memory.count_tokens(lines[-2:])) == lines[-2:]
    legacy = [HumanMessage("旧问题"), AIMessage("旧答复")]
    assert memory.build_window(legacy, 11, 25, max_tokens=500) == legacy
    assert memory.build_window(lines, 11, 25, max_tokens=1) == lines[-2:]


def test_turn_boundary_uses_persisted_assistant_id():
    lines = [human(7, "旧问题"), AIMessage("旧答复", response_metadata={"db_msg_id": 9}),
             human(15, "最近问题"), AIMessage("最近答复")]
    assert memory.next_layer1_from(lines, 0, memory.count_tokens(lines[-2:])) == 9
    assert memory.next_layer1_from(lines, 9, memory.count_tokens(lines[-2:])) == 9
    assert memory.next_layer1_from(lines, 0, memory.count_tokens(lines)) == 0


def test_budget_reserves_current_peak_separately_from_settled_history(monkeypatch):
    monkeypatch.setattr(settings, "model_context_window", 60_000)
    monkeypatch.setattr(settings, "context_budget_turns", 1)
    config = budget.compute()
    assert config.window == 60_000
    assert config.per_turn == (settings.max_user_input_tokens + settings.max_output_tokens
                               + settings.max_agent_steps * settings.layer2_tool_keep_tokens)
    assert config.fixed == (settings.system_prompt_tokens + budget.evidence_tokens()
                            + budget.summary_tokens() + settings.max_output_tokens + settings.budget_safety_margin)
    assert config.peak == (settings.max_user_input_tokens + settings.max_agent_steps
                           * (settings.tool_result_max_tokens + settings.agent_step_ai_tokens))
    assert config.sliding == config.per_turn
    assert config.limited_by == "turns"
    limited = budget.compute(config.fixed + config.peak + 123)
    assert limited.sliding == 123 and limited.healthy and limited.limited_by == "window"
    assert not budget.compute(config.fixed + config.peak - 1).healthy
    assert budget.lookup_window("provider/deepseek-flash")[1]
    assert not budget.lookup_window("unknown")[1]
    assert "peak=" in budget.describe(config)


async def test_model_receives_fixed_system_and_summary_in_all_three_paths(monkeypatch, caplog):
    call = {"name": "query_order", "args": {}, "id": "c1"}
    old = [human(1, "已摘要原文"), AIMessage("已摘要答复"), human(3, "中间问题"), AIMessage("中间答复"),
           AIMessage("", tool_calls=[{**call, "id": "incomplete"}]), human(6, "最开始那笔呢？")]
    state = {"conversation_id": 1, "messages": old, "route": "refund_flow", "order_data": {"order_id": "1001"},
             "evidence": "编号政策", "summary": "用户咨询订单 1001。", "summary_upto_msg_id": 2,
             "layer1_from_msg_id": 5}
    seen = {}

    async def resolve(query, history):
        seen["coref"] = [message.text for message in history]
        return query

    async def classify(query, *, context):
        seen["intent"] = context
        return {"intent": "退款退货", "confidence": 1.0}

    monkeypatch.setattr(nodes.coref, "resolve", resolve)
    monkeypatch.setattr(nodes.intent, "classify", classify)
    with caplog.at_level(logging.INFO):
        await nodes.resolve_reference(state)
        await nodes.classify_intent(state)
        first = nodes._agent_messages(state)
        nodes._log_model_context(state, first)

    assert [message.text for message in first if isinstance(message, SystemMessage)] == [AGENT_SYSTEM]
    assert [message.text for message in first[1:4]] == ["中间问题", "中间答复", "最开始那笔呢？"]
    assert "用户咨询订单 1001。" in first[-1].text
    assert "编号政策" in first[-1].text and '"order_id": "1001"' in first[-1].text
    assert seen["coref"][0] == memory.summary_line(state["summary"])
    assert seen["intent"].startswith(seen["coref"][0]) and "已摘要原文" not in seen["intent"]
    second = nodes._agent_messages({**state, "messages": [*old, AIMessage("", tool_calls=[call]),
                                                          ToolMessage("已签收", tool_call_id="c1")]})
    assert second[:len(first)] == first
    assert second[-1].tool_call_id == "c1"
    assert "model_ctx" in caplog.text and "history_ctx" in caplog.text
    assert "用户咨询订单 1001。" in caplog.text and "已摘要原文" not in caplog.text


@pytest.mark.parametrize("body", ['{"summary":"事实"}', '```json\n{"summary":"事实"}\n```',
                                  '{"summary":7}', '{"summary":"事实","extra":""}',
                                  '{"summary":"事实","summary":"编造"}'])
async def test_summary_parses_strict_json(monkeypatch, body):
    class Model:
        def bind(self, **kwargs):
            assert kwargs["response_format"] == {"type": "json_object"}
            return self

        async def ainvoke(self, messages):
            assert "旧事实" in messages[-1].text and "新对话" in messages[-1].text
            return AIMessage(body)

    monkeypatch.setattr(summarizer, "get_chat_model", lambda **kw: Model())
    if body == '{"summary":"事实"}':
        assert await summarizer.summarize_dialog("旧事实", "新对话") == "事实"
    else:
        with pytest.raises(ValueError):
            await summarizer.summarize_dialog("旧事实", "新对话")


async def test_settlement_schedules_once_and_returns_before_summary(monkeypatch):
    scheduled = asyncio.Event()
    finish = asyncio.Event()
    updates = []
    old_reply = AIMessage("很长的答复" * 40, response_metadata={"db_msg_id": 2})
    messages = [human(1, "订单 1001 的处理进度"), old_reply, human(3, "下一轮"), AIMessage("回复")]

    async def save(cid, msg_id):
        updates.append((cid, msg_id))

    async def summarize(cid, expected_upto):
        scheduled.set()
        assert (cid, expected_upto) == (75, 0)
        await finish.wait()

    monkeypatch.setattr(settings, "context_window_max_tokens", 150)
    monkeypatch.setattr(runtime.repository, "update_layer1_from", save)
    monkeypatch.setattr(summarizer, "run_summary", summarize)
    await runtime.settle_layers(75, {"messages": messages})
    await asyncio.wait_for(scheduled.wait(), timeout=1)
    task = summarizer._tasks[75]
    try:
        assert not task.done() and updates == [(75, 2)]
        await runtime.settle_layers(75, {"messages": messages, "layer1_from_msg_id": 2})
        assert summarizer._tasks[75] is task and updates == [(75, 2)]
    finally:
        finish.set()
        await task
    assert 75 not in summarizer._tasks
