import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import SecretStr
from sqlalchemy.exc import SQLAlchemyError

from app.api import observability as reports_api
from app.config import settings
from app.core import flywheel, jobs, observability
from app.core.confidence import compute_evidence_confidence, snapshot_from_hits
from app.db import repository
from app.graph import nodes, runtime
from app.graph.build import build_graph
from app.kb import dualwrite
from app.main import app
from scripts.cost_by_intent import aggregate
from scripts import eval_flywheel


@pytest.fixture
async def client():
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield client


def test_confidence_handles_empty_single_and_flat_evidence():
    empty = compute_evidence_confidence([])
    assert empty.score == 0 and empty.signals["valid_count"] == 0
    hits = [{"question": "保修多久", "answer": "一年", "rerank_score": .9}]
    single = compute_evidence_confidence(hits)
    assert single.signals == {"top1_score": .9, "valid_count": 1, "margin": .9, "key_clause_hit": True}
    assert single.score == pytest.approx(.7967)
    flat = compute_evidence_confidence(hits * 4)
    assert flat.signals["valid_count"] == 4 and flat.signals["margin"] == 0
    assert flat.score == pytest.approx(.75)
    assert len(snapshot_from_hits(hits * 4)) == 3


@pytest.mark.parametrize("weak", [True, False])
async def test_gate_sets_pool_source_and_keeps_evidence(monkeypatch, weak):
    monkeypatch.setattr(settings, "evidence_confidence_threshold", .5)
    hit = {"id": 1, "question": "测试问题", "answer": "测试材料", "rerank_score": .12 if weak else .9}
    monkeypatch.setattr(nodes.retrieval, "search_knowledge", AsyncMock(return_value=[hit]))
    semantic_check = AsyncMock(return_value=("self_check", "材料未覆盖所问型号"))
    monkeypatch.setattr(nodes, "assess_evidence", semantic_check)
    insert = AsyncMock()
    monkeypatch.setattr(repository, "insert_low_confidence", insert)
    state = {"conversation_id": 1, "messages": [HumanMessage("用户原话")]}
    update = await nodes.retrieve_knowledge(state)
    assert not update["evidence_strong"]
    assert semantic_check.await_count == int(not weak)
    source = "retrieval_low_conf" if weak else "self_check"
    assert update["fallback_source"] == source
    assert "top1=" in update["low_confidence_reason"]
    result = await nodes.fallback_reply({**state, **update})
    insert.assert_awaited_once_with(1, "用户原话", source, update["low_confidence_reason"], snapshot_from_hits([hit]))
    assert result["suggested_actions"] == [{"type": "transfer_human"}]


async def test_feedback_uses_only_the_matching_latest_turn(client, monkeypatch):
    insert = AsyncMock()
    chunks = [{"question": "猫窝", "answer": "测试答案", "rerank_score": .6}]
    graph = SimpleNamespace(aget_state=AsyncMock(return_value=SimpleNamespace(values={
        "messages": [HumanMessage("旧问题"), HumanMessage("新问题"), AIMessage("答复")],
        "retrieved_snapshot": chunks,
    })))
    monkeypatch.setattr(runtime, "get_graph", lambda: graph)
    monkeypatch.setattr(repository, "get_conversation", AsyncMock(return_value=object()))
    monkeypatch.setattr(repository, "insert_low_confidence", insert)
    for rating, question in [("up", "新问题"), ("down", "新问题"), ("down", "旧问题")]:
        response = await client.post("/api/feedback", json={"conversation_id": 9, "rating": rating, "question": question})
        assert response.status_code == 200
    assert [call.args for call in insert.await_args_list] == [
        (9, "新问题", "user_feedback", "用户反馈未解决", chunks),
        (9, "旧问题", "user_feedback", "用户反馈未解决", None),
    ]


@pytest.mark.parametrize("response_text", ['{', '{"matched_question_id": 99, "normalized_question": "问题", "ai_suggested_answer": "示例"}'])
async def test_normalize_refuses_bad_json_and_unknown_id(monkeypatch, response_text):
    chain = SimpleNamespace(ainvoke=AsyncMock(return_value=AIMessage(response_text)))
    monkeypatch.setattr(flywheel, "get_chat_model", lambda **kwargs: SimpleNamespace(bind=lambda **kwargs: chain))
    with pytest.raises(ValueError):
        await flywheel.normalize_question("原话", [{"id": 1, "normalized_question": "问题"}])
    chain.ainvoke.assert_awaited_once()


@pytest.mark.mysql
async def test_pipeline_merges_and_closed_reviews_stay_closed(client, db_session_factory, monkeypatch, tmp_path):
    monkeypatch.setattr(flywheel, "ROOT_DIR", tmp_path)
    chunks = [{"question": "猫窝", "answer": "测试材料", "rerank_score": .23}]
    await repository.insert_low_confidence(None, "这个窝能机洗不", "retrieval_low_conf", "分低", chunks)
    await repository.insert_low_confidence(None, "猫窝可以放洗衣机嘛", "user_feedback", None)
    failed_id = await repository.insert_low_confidence(None, "坏输出", "self_check", None)
    before = (await client.get("/api/review/queue")).json()
    assert before["pending_merge"] == 3
    assert before["items"] == [] and before["job"]["name"] == "flywheel"

    async def normalize(question, candidates):
        if question == "坏输出":
            raise ValueError("invalid JSON")
        return flywheel.NormalizeResult(normalized_question="猫窝能否机洗", ai_suggested_answer="查洗涤标签",
                                        matched_question_id=candidates[0]["id"] if candidates else None)

    monkeypatch.setattr(flywheel, "normalize_question", normalize)
    assert await flywheel.process_pending() == flywheel.BatchResult(processed=2, created=1, merged=1, skipped=1)
    assert [row.id for row in await repository.fetch_unmatched_low_conf(20)] == [failed_id]
    queue = (await client.get("/api/review/queue")).json()
    assert queue["pending_merge"] == 1
    item = next(row for row in queue["items"] if row["normalized_question"] == "猫窝能否机洗")
    assert item["occurrence_count"] == 2 and item["ai_suggested_answer"] == "查洗涤标签"
    detail = (await client.get(f"/api/review/{item['id']}")).json()
    assert detail["raw_questions"][1]["retrieved_chunks"] == chunks
    assert (await client.post(f"/api/review/{item['id']}/reject")).json()["review_status"] == "驳回"
    await repository.insert_low_confidence(None, "能机洗吗", "self_check", None)
    assert await flywheel.process_pending() == flywheel.BatchResult(processed=1, merged=1, skipped=1)
    updated, _ = await repository.get_review_detail(item["id"])
    assert (updated.review_status, updated.occurrence_count) == ("驳回", 3)
    assert (await client.post(f"/api/review/{item['id']}/approve", json={"approved_answer": "冷水洗"})).status_code == 409


async def test_review_can_start_the_allowlisted_merge_job(client, monkeypatch, tmp_path):
    invocations = []

    def launch(argv, **options):
        invocations.append(argv)
        return SimpleNamespace(poll=lambda: None)

    monkeypatch.setattr(jobs, "LOG_DIR", tmp_path)
    monkeypatch.setattr(jobs, "_runs", {})
    monkeypatch.setattr(jobs.subprocess, "Popen", launch)
    response = await client.post("/api/jobs/flywheel")
    assert response.status_code == 202 and response.json()["state"] == "running"
    assert len(invocations) == 1 and invocations[0][1:] == ["-X", "utf8", "-m", "scripts.flywheel_pipeline"]


@pytest.mark.mysql
async def test_approval_rolls_back_on_vector_error_and_can_retry(client, db_session_factory, monkeypatch):
    pending = await repository.insert_low_confidence(None, "测试", "self_check", None)
    await repository.match_review_item(pending, "测试知识问题", "需确认", None)
    reviews, _ = await repository.list_review_queue("待审")
    item = next(row for row in reviews if row.normalized_question == "测试知识问题")
    initial = await repository.knowledge_stats()
    vectorize = AsyncMock(side_effect=RuntimeError("Milvus unavailable"))
    cleanup = AsyncMock()
    monkeypatch.setattr(dualwrite, "vectorize_chunks", vectorize)
    monkeypatch.setattr(dualwrite, "remove_vectors", cleanup)
    url = f"/api/review/{item.id}/approve"
    assert (await client.post(url, json={"approved_answer": "   "})).status_code == 422
    assert (await client.post(url, json={"approved_answer": "核准答案"})).status_code == 503
    assert (await repository.get_review_detail(item.id))[0].review_status == "待审"
    assert await repository.knowledge_stats() == initial
    cleanup.assert_awaited_once()
    vectorize.side_effect = None
    assert (await client.post(url, json={"approved_answer": "  核准答案  "})).json()["review_status"] == "通过"
    chunk = next(row for row in await repository.list_recent_chunks() if row.questions == "测试知识问题")
    assert (chunk.answer, chunk.vectorize_status, chunk.vector_id) == ("核准答案", "done", str(chunk.id))
    assert (await client.post(f"/api/review/{item.id}/reject")).status_code == 409


def test_langfuse_is_optional(monkeypatch):
    monkeypatch.setattr(settings, "langfuse_public_key", "pk")
    monkeypatch.setattr(settings, "langfuse_secret_key", SecretStr(""))
    monkeypatch.setattr(settings, "langfuse_base_url", "http://localhost:3000")
    assert observability.graph_callback() is None
    assert observability.get_langfuse() is None
    assert runtime._config(9)["metadata"]["langfuse_session_id"] == "9"


async def test_main_agent_keeps_graph_callbacks_when_adding_token_callback(monkeypatch, fake_repository):
    parent = BaseCallbackHandler()

    async def answer(messages, *, config):
        handlers = config["callbacks"].handlers
        assert parent in handlers and any(isinstance(handler, nodes._LatestUsage) for handler in handlers)
        return AIMessage("订单答复")

    monkeypatch.setattr(nodes.coref, "resolve", AsyncMock(return_value="查订单"))
    monkeypatch.setattr(nodes.intent, "classify", AsyncMock(return_value={"intent": "订单", "confidence": .9}))
    monkeypatch.setattr(nodes.registry, "get_all_specs", AsyncMock(return_value={}))
    monkeypatch.setattr(nodes, "get_chat_model", lambda **kwargs: SimpleNamespace(ainvoke=answer))
    cid = await repository.create_conversation("ch09")
    state = {"conversation_id": cid, "messages": [HumanMessage("查订单")]}
    result = await build_graph().with_config({"callbacks": [parent]}).ainvoke(state)
    assert result["answer"] == "订单答复"


def test_cost_counts_each_trace_and_keeps_untagged_generation_tokens():
    assert aggregate([
        {"traceId": "1", "tags": [], "sum_totalTokens": 20},
        {"traceId": "1", "tags": ["intent:订单"], "sum_totalTokens": 80},
        {"traceId": "2", "tags": "intent:订单", "sum_totalTokens": 40},
        {"traceId": "3", "tags": ["intent:闲聊"], "sum_totalTokens": 0},
        {"traceId": "4", "tags": [], "sum_totalTokens": 100},
    ]) == [
        {"intent": "订单", "count": 2, "tokens": 140, "average_tokens": 70, "share": 1},
        {"intent": "闲聊", "count": 1, "tokens": 0, "average_tokens": 0, "share": 0},
    ]


async def test_observability_keeps_file_reports_when_mysql_fails(client, monkeypatch, tmp_path):
    monkeypatch.setattr(reports_api, "REPORT_DIR", tmp_path)
    monkeypatch.setattr(repository, "list_eval_runs", AsyncMock(side_effect=SQLAlchemyError("offline")))
    cost = {"rows": [{"intent": "订单", "count": 1, "tokens": 2, "average_tokens": 2, "share": 1}]}
    (tmp_path / "cost_by_intent.json").write_text(json.dumps(cost), encoding="utf-8")
    response = (await client.get("/api/observability/overview")).json()
    assert response["cost"]["report"] == cost
    assert response["evaluation"]["error"] and not response["evaluation"]["present"]
    assert response["calibration"]["active_threshold"] == settings.evidence_confidence_threshold


async def test_eval_counts_successful_scores_and_records_failed_items(monkeypatch):
    monkeypatch.setattr(eval_flywheel, "check_sufficient", AsyncMock(return_value=(None, None)))
    monkeypatch.setattr(eval_flywheel, "generate_answer", AsyncMock(side_effect=["答案", ValueError("失败")]))
    monkeypatch.setattr(eval_flywheel, "judge_faithfulness", AsyncMock(return_value=SimpleNamespace(faithful=True)))
    samples = [
        {"id": "A1", "query": "可答一", "expect_section": "洗护", "should_refuse": False},
        {"id": "A2", "query": "可答二", "expect_section": "洗护", "should_refuse": False},
        {"id": "D1", "query": "无对应材料", "should_refuse": True},
    ]
    hit = [{"id": 1, "question": "猫毯洗护", "answer": "冷水洗", "section_path": "洗护", "rerank_score": .9}]
    metrics = await eval_flywheel.measure(samples, [hit, hit, []])
    assert (metrics["recall_at_10"], metrics["faithfulness"], metrics["refusal_rate"]) == (1, 1, 1)
    assert (metrics["faithfulness_n"], metrics["refusal_n"], metrics["failure_count"]) == (1, 1, 1)
    assert metrics["failed_items"] == [{"id": "A2", "stage": "生成", "error": "ValueError", "status": None}]
