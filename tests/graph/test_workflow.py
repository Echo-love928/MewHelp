from collections import deque

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGenerationChunk
from langgraph.graph.message import add_messages

from app.config import settings
from app.core.prompts import CHITCHAT_REPLY, FALLBACK_REPLY, OTHER_REPLY, STEP_LIMIT_REPLY
from app.graph import nodes
from app.graph.build import build_graph
from app.graph.routing import route_by_intent, should_continue
from app.graph.state import merge_dict


def test_state_and_routes():
    assert merge_dict({"a": 1, "b": 2}, {"a": 9}) == {"a": 9, "b": 2}
    assert merge_dict(None, {"a": 1}) == {"a": 1}
    assert [m.text for m in add_messages([HumanMessage("问")], [AIMessage("答")])] == ["问", "答"]
    mapping = {
        "商品咨询": "knowledge", "退款退货": "refund_flow", "物流": "business",
        "订单": "business", "售后": "refund_flow", "投诉": "escalate",
        "人工": "business",
        "闲聊": "fallback_script", "其他": "fallback_script",
    }
    assert {intent: route_by_intent({"intent": intent}) for intent in mapping} == mapping
    assert route_by_intent({"intent": "商品咨询", "resolved_query": "最近猫粮有什么优惠活动"}) == "business"
    assert route_by_intent({"intent": "商品咨询", "resolved_query": "当前优惠券使用规则"}) == "knowledge"
    assert route_by_intent({"intent": "未知"}) == "business"
    assert should_continue({"messages": [AIMessage("已答完")], "steps": settings.max_agent_steps}) == "stop"


def tool_call(name, **args):
    return {"name": name, "args": args, "id": name}


def script_model(monkeypatch, *replies):
    remaining = deque(replies)

    class Model:
        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages, **kwargs):
            reply = remaining.popleft()
            return reply(messages) if callable(reply) else reply

    monkeypatch.setattr(nodes, "get_chat_model", lambda **_: Model())
    return remaining


async def run_graph(monkeypatch, fake_repository, label, question):
    async def classify(_, **kwargs):
        return {"intent": label, "confidence": 0.95}

    monkeypatch.setattr(nodes.intent, "classify", classify)
    cid = await nodes.repository.create_conversation("u1")
    return await build_graph().ainvoke({"messages": [HumanMessage(question)], "conversation_id": cid})


async def test_weak_evidence_stops_before_generation(monkeypatch, fake_repository):
    recorded = []

    async def search(query):
        assert query == "这款猫粮有多重"
        return []

    async def record(*args):
        recorded.append(args)

    monkeypatch.setattr(nodes.retrieval, "search_knowledge", search)
    monkeypatch.setattr(nodes.repository, "insert_low_confidence", record)
    script_model(monkeypatch)
    out = await run_graph(monkeypatch, fake_repository, "商品咨询", "这款猫粮有多重")
    assert out["answer"] == FALLBACK_REPLY
    assert out["trace"]["forced_rag"] and out["trace"]["confidence"] == "weak"
    assert out.get("steps", 0) == 0
    assert [(args[1], args[2]) for args in recorded] == [("这款猫粮有多重", "retrieval_low_conf")]


async def test_strong_evidence_is_given_to_agent(monkeypatch, fake_repository):
    async def search(_):
        return [{"id": 7, "question": "猫粮规格", "answer": "每袋五千克", "rerank_score": 0.95}]

    async def assess(query, hits):
        assert hits[0]["id"] == 7
        return None, None

    def answer(messages):
        assert messages[0].type == "system" and messages[0].text == nodes.AGENT_SYSTEM
        assert messages[-1].type == "human" and "[1]" in messages[-1].text and "每袋五千克" in messages[-1].text
        return AIMessage("这款猫粮每袋五千克。[1]")

    monkeypatch.setattr(nodes.retrieval, "search_knowledge", search)
    monkeypatch.setattr(nodes, "assess_evidence", assess)
    script_model(monkeypatch, answer)
    out = await run_graph(monkeypatch, fake_repository, "商品咨询", "这款猫粮有多重")
    assert out["answer"].endswith("[1]")
    assert out["trace"]["confidence"] == "strong"
    assert out["citations"][0]["chunk_id"] == 7


async def test_react_uses_previous_tool_result_and_counts_usage(monkeypatch, fake_repository, mcp_urls):
    import json

    def logistics(messages):
        assert isinstance(messages[-1], ToolMessage)
        tracking = json.loads(messages[-1].text)["tracking_no"]
        return AIMessage("", tool_calls=[tool_call("query_logistics", tracking_no=tracking)])

    script_model(monkeypatch,
                 AIMessage("", tool_calls=[tool_call("query_order", order_id="1001")]),
                 logistics, AIMessage("正在运输。", usage_metadata={
                     "input_tokens": 10, "output_tokens": 3, "total_tokens": 13,
                 }))
    out = await run_graph(monkeypatch, fake_repository, "物流", "订单1001的物流在哪")
    assert out["answer"] == "正在运输。"
    assert out["trace"]["steps"] == 3 and out["trace"]["tokens_used"] == 13
    assert [item["name"] for item in out["tool_results"]] == ["query_order", "query_logistics"]
    assert all(item["ok"] for item in out["tool_results"])


async def test_continued_tool_calls_at_cap_return_fallback(monkeypatch, fake_repository):
    monkeypatch.setattr(settings, "max_agent_steps", 1)
    script_model(monkeypatch, AIMessage("草稿", tool_calls=[tool_call("query_order", order_id="1001")]))
    out = await run_graph(monkeypatch, fake_repository, "订单", "查订单")
    assert out["answer"] == STEP_LIMIT_REPLY and out["trace"]["stop"] == "step_limit"
    assert not out.get("tool_results")


async def test_cumulative_stream_usage_is_only_counted_once(monkeypatch, fake_repository):
    class Model:
        def bind_tools(self, _):
            return self

        async def ainvoke(self, messages, config):
            callbacks = config["callbacks"]
            handler, = getattr(callbacks, "handlers", callbacks)
            for total in (10, 11, 12):
                chunk = AIMessageChunk("", usage_metadata={
                    "input_tokens": 10, "output_tokens": total - 10, "total_tokens": total,
                })
                handler.on_llm_new_token("", chunk=ChatGenerationChunk(message=chunk))
            return AIMessage("答复", usage_metadata={"input_tokens": 30, "output_tokens": 3, "total_tokens": 33})

    monkeypatch.setattr(nodes, "get_chat_model", lambda **_: Model())
    out = await run_graph(monkeypatch, fake_repository, "订单", "查订单")
    assert out["trace"]["tokens_used"] == 12


async def test_incomplete_ticket_is_returned_to_model_without_pausing(monkeypatch, fake_repository):
    def close(messages):
        assert isinstance(messages[-1], ToolMessage)
        assert "参数校验未通过" in messages[-1].text
        return AIMessage("请描述需要跟进的问题。")

    script_model(monkeypatch, AIMessage("", tool_calls=[
        tool_call("create_ticket", ticket_type="售后", description="   "),
    ]), close)
    out = await run_graph(monkeypatch, fake_repository, "人工", "为我的订单创建工单")
    assert not out["suggested_actions"] and not out.get("__interrupt__")
    assert out["answer"] == "请描述需要跟进的问题。"


async def test_complaint_and_chitchat_exit_without_agent(monkeypatch, fake_repository):
    script_model(monkeypatch)
    complaint = await run_graph(monkeypatch, fake_repository, "投诉", "我要投诉")
    assert [item["type"] for item in complaint["suggested_actions"]] == ["transfer_human", "create_ticket"]
    assert complaint["suggested_actions"][1]["draft"]["description"] == "我要投诉"
    chat = await run_graph(monkeypatch, fake_repository, "闲聊", "你好")
    assert chat["answer"] == CHITCHAT_REPLY
    other = await run_graph(monkeypatch, fake_repository, "其他", "画一张地图")
    assert other["answer"] == OTHER_REPLY
