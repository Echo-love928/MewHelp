from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from app.graph import nodes
from app.graph.state import ConversationState
from app.tools import business


async def test_fetch_order_accepts_explicit_ids_and_does_not_guess_years():
    out = await nodes.fetch_order({"resolved_query": "订单号是 AB-1001，这个能退吗？"})
    assert out["order_id"] == "AB-1001"
    assert out["order_data"] == business.order_snapshot("AB-1001")
    builder = StateGraph(ConversationState)
    builder.add_node(nodes.fetch_order)
    builder.add_edge(START, "fetch_order")
    builder.add_edge("fetch_order", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    state = await graph.ainvoke({"resolved_query": "2026年买的猫砂盆能退吗", "user_id": "u1"},
                                {"configurable": {"thread_id": "fetch"}})
    payload = state["__interrupt__"][0].value
    assert payload["type"] == "select_order"
    assert payload["orders"] == business.list_user_orders("u1")
    assert len({order["order_id"] for order in payload["orders"]}) == len(payload["orders"])


async def test_retrieve_policy_merges_duplicate_chunks(monkeypatch):
    visited = []

    async def expand(seed):
        assert "已签收" in seed and "猫粮" in seed
        return ["退货规则", "质量问题", "签收期限"]

    async def search(query, *, content_type, rewrite):
        assert content_type == "policy" and rewrite.standard == query
        visited.append(query)
        return [{"id": key, "question": query, "answer": query, "rerank_score": score}
                for key, score in {"退货规则": [(1, 0.6)], "质量问题": [(1, 0.9)], "签收期限": [(2, 0.8)]}[query]]

    monkeypatch.setattr(nodes.query_understanding, "expand_queries", expand)
    monkeypatch.setattr(nodes.retrieval, "search_knowledge", search)
    out = await nodes.retrieve_policy({"messages": [HumanMessage("这个能退吗")],
                                       "resolved_query": "猫粮能退吗", "order_data": {"status": "已签收"}})
    assert visited == ["退货规则", "质量问题", "签收期限"]
    assert [(item["chunk_id"], item["question"]) for item in out["citations"]] == [(1, "质量问题"), (2, "签收期限")]
    assert out["trace"]["retrieve_policy"]["hits"] == 2
