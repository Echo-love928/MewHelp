import json
from unittest.mock import AsyncMock

import httpx
import pytest
from sqlalchemy import select

from app.api import rageval
from app.core import rag, retrieval
from app.db import repository
from app.db.models import LowConfidenceQuestion
from app.main import app
from app.tools.builtin.faq import query_faq
from scripts.eval_ch04 import evidence_coverage, retrieval_scores
from scripts.smoke_milvus_bm25 import main as smoke_milvus
from scripts.validate_eval_ch04 import load_samples, validate


@pytest.mark.milvus
def test_standalone_native_bm25_rrf_and_filter():
    smoke_milvus()


def test_evaluation_fixture_and_grouped_partial_credit():
    assert len(load_samples()) == 300
    assert not validate(load_samples())
    sample = {"expect_sections_all": [["发货时效", "发货周期"], ["支付方式"]], "expect_points": ["48 小时", "微信"]}
    hits = [{"section_path": "商品 / 发货周期", "answer": "48小时内发出"}]
    assert retrieval_scores(sample, hits) == {"recall_at_5": 0.5, "mrr": 0.5}
    assert evidence_coverage(sample, hits) == 0.5


async def test_faq_gates_before_generation_and_numbers_head_tail(monkeypatch):
    hits = [{"id": i, "question": f"问题 {i}", "answer": f"证据 {i}", "score": 1,
             "rerank_score": score, "section_path": "章节"}
            for i, score in enumerate((0.8, 0.7, 0.6, 0.5), 1)]
    search = AsyncMock(return_value=[])
    check = AsyncMock(return_value=rag.EvidenceCheck(useful=False, reason="无法核对型号"))
    monkeypatch.setattr(retrieval, "search_knowledge", search)
    monkeypatch.setattr(rag, "structured", check)
    payload = {"keyword": "运费怎么算"}
    assert (await query_faq.ainvoke(payload))["source"] == "retrieval_low_conf"
    check.assert_not_awaited()
    search.return_value = hits
    refusal = await query_faq.ainvoke(payload)
    assert refusal["source"] == "self_check" and not refusal["citations"]
    check.return_value = rag.EvidenceCheck(useful=True, reason="有依据")
    items = (await query_faq.ainvoke(payload))["citations"]
    assert [(item["n"], item["chunk_id"]) for item in items] == [(1, 1), (2, 3), (3, 4), (4, 2)]
    assert rag.format_evidence([{"question": "问题", "answer": "证据"}]) == "[1] 问题\n问题：问题\n证据"


@pytest.mark.mysql
async def test_faith_case_api_recurrence_and_current_run_rates(db_session_factory, monkeypatch, tmp_path):
    report = tmp_path / "result.json"
    monkeypatch.setattr(rageval, "REPORT_FILE", report)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.get("/api/rag-eval/overview")).json()["present"] is False
        report.write_text("{", encoding="utf-8")
        assert (await client.get("/api/rag-eval/overview")).json()["present"] is False
        case = dict(eval_id="QA1", bucket="A_policy", query="怎么测试", strategy="hybrid_rerank",
                    answer="证据[1]", reason="超出证据", citations=[{"n": 1, "answer": "证据"}], judge_model="test")
        assert not await repository.upsert_faith_case(**case)
        assert not await repository.upsert_faith_case(**{**case, "eval_id": "QA2"})
        rows = (await client.get("/api/rag-eval/faith-cases?status=未解决&size=1")).json()
        assert rows["total"] == 2 and len(rows["items"]) == 1
        row = next(item for item in (await client.get("/api/rag-eval/faith-cases")).json()["items"] if item["eval_id"] == "QA1")
        assert row["citations"] == case["citations"]
        route = f"/api/rag-eval/faith-cases/{row['id']}/status"
        assert (await client.post(route, json={"status": "已解决", "resolution": " "})).status_code == 400
        assert (await client.post(route, json={"status": "x"})).status_code == 422
        assert (await client.post(route, json={"status": "已解决", "resolution": "完善证据"})).status_code == 200
        report.write_text(json.dumps({"meta": {"dataset_size": 300}, "retrieval": {"vector": {}},
                                      "evidence_coverage": {}, "generation": {"faithfulness_cases": [case]}}), encoding="utf-8")
        overview = (await client.get("/api/rag-eval/overview")).json()
        assert overview["retrieval"] == {"vector": {}}
        assert overview["hallucination"]["confirmed_rate"] == 1 / 300
        assert overview["hallucination"]["judge_rate"] == 1 / 300
        assert await repository.upsert_faith_case(**case)
        rows = (await client.get("/api/rag-eval/faith-cases")).json()["items"]
        row = next(item for item in rows if item["eval_id"] == "QA1")
        assert row["status"] == "未解决" and row["seen_count"] == 2 and row["resolution"] is None
        assert row["resolved_at"] is not None


@pytest.mark.mysql
async def test_low_confidence_keeps_original_turn(db_session_factory):
    conversation_id = await repository.create_conversation("rag-test-user")
    await repository.insert_low_confidence(conversation_id, "邮费究竟多少钱啊", "self_check", "缺少区间")
    async with db_session_factory() as session:
        row = await session.scalar(select(LowConfidenceQuestion).where(LowConfidenceQuestion.conversation_id == conversation_id))
    assert row.raw_question == "邮费究竟多少钱啊" and row.reason == "缺少区间"


async def test_rerank_sorts_and_limits_returned_documents(monkeypatch):
    from pydantic import SecretStr
    from app.core import rerank

    async def respond(request):
        assert request.headers["Authorization"] == "Bearer test-key"
        body = json.loads(request.content)
        assert body["model"] == "BAAI/bge-reranker-v2-m3" and body["top_n"] == 2
        return httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.15},
                                                      {"index": 2, "relevance_score": 0.95}]})

    original_client = httpx.AsyncClient
    monkeypatch.setattr(rerank.settings, "rerank_api_key", SecretStr("test-key"))
    monkeypatch.setattr(rerank.httpx, "AsyncClient", lambda **kwargs: original_client(transport=httpx.MockTransport(respond), **kwargs))
    hits = [{"id": i, "question": "问题", "answer": str(i), "score": 0.5} for i in range(3)]
    assert await rerank.rerank("没有材料", [], 2) == []
    ranked = await rerank.rerank("问题", hits, 2)
    assert [(row["id"], row["rerank_score"]) for row in ranked] == [(2, 0.95), (0, 0.15)]


async def test_comparable_answer_coverage_with_online_faithfulness_gate(monkeypatch, tmp_path):
    from scripts import eval_ch04

    sample = {"id": "A1", "bucket": "A_policy", "query": "运费？", "expect_points": ["包邮"], "should_refuse": False}
    docs = [{"id": 1, "question": "其他主题", "answer": "证据", "score": 1.0, "rerank_score": 0.03}]
    generate = AsyncMock(return_value="包邮[1]")
    monkeypatch.setattr(eval_ch04, "generate_answer", generate)
    monkeypatch.setattr(eval_ch04, "judge_coverage", AsyncMock(return_value=1.0))
    judge = AsyncMock()
    monkeypatch.setattr(eval_ch04, "judge_faithfulness", judge)
    evaluation = eval_ch04.Evaluation([sample], tmp_path)
    result = await evaluation.generate({"A1": dict.fromkeys(eval_ch04.STRATEGIES, docs)}, {"meta": {}})
    assert all(strategy["overall"] == 1.0 for strategy in result["answer_coverage"].values())
    assert generate.await_count == 4
    judge.assert_not_awaited()


async def test_eval_keeps_mechanical_refusals_when_model_balance_exhausted(monkeypatch, tmp_path):
    from scripts import eval_ch04

    class CreditError(Exception):
        status_code = 402

    monkeypatch.setattr(eval_ch04, "GENERATION_CONCURRENCY", 1)
    generate = AsyncMock(side_effect=CreditError)
    monkeypatch.setattr(eval_ch04, "generate_answer", generate)
    graded = {"id": "B1", "bucket": "B_model", "query": "猫砂盆型号？", "expect_points": ["猫砂盆"], "should_refuse": False}
    ungraded = {"id": "D1", "bucket": "D_absent", "query": "卖汽车吗？", "expect_points": [], "should_refuse": True}
    docs = [{"id": 1, "question": "型号", "answer": "猫砂盆", "score": 1.0, "rerank_score": 0.99}]
    evaluation = eval_ch04.Evaluation([graded, ungraded], tmp_path)
    report = {"meta": {}}
    result = await evaluation.generate({"B1": dict.fromkeys(eval_ch04.STRATEGIES, docs), "D1": {"hybrid_rerank": []}}, report)
    assert evaluation.generation_blocker == 402 and generate.await_count == 1
    assert result['refusal_rate'] == 1.0 and result['refusal_n'] == 1
    assert report['meta']['failure_statuses'] == {'生成 HTTP 402': 1}
    assert [(item['id'], item['strategy'], item['state']) for item in report['meta']['failed_items']] == [
        ('B1', 'vector', 'failed'), ('B1', 'bm25', 'skipped'),
        ('B1', 'hybrid', 'skipped'), ('B1', 'hybrid_rerank', 'skipped'),
    ]


@pytest.mark.parametrize(('raw_score', 'normalized_score', 'expected_score', 'calls'), [
    (0.8, 0.2, 0.8, ['我想换个新的咋整']),
    (0.12, 0.85, 0.85, ['我想换个新的咋整', '如何申请换货']),
    (0.12, 0.22, 0.12, ['我想换个新的咋整', '如何申请换货']),
    (0.12, None, 0.12, ['我想换个新的咋整', '如何申请换货']),
])
async def test_rerank_retries_with_normalized_query_only_on_low_confidence(
    monkeypatch, raw_score, normalized_score, expected_score, calls,
):
    from app.core.query_understanding import QueryRewrite

    hit = {'id': 1, 'question': '换货流程', 'answer': '联系客服登记', 'score': 1.0}
    raw = '我想换个新的咋整'
    standard = '如何申请换货'
    monkeypatch.setattr(retrieval.settings, 'rerank_min_score', 0.3)
    monkeypatch.setattr(retrieval.milvus_client, 'hybrid_search', lambda *_: [hit])
    rerank = AsyncMock(side_effect=[
        [{**hit, 'rerank_score': raw_score}],
        TimeoutError() if normalized_score is None else [{**hit, 'rerank_score': normalized_score}],
    ])
    monkeypatch.setattr(retrieval, 'rerank', rerank)
    results = await retrieval.search_knowledge(raw, vector=[1.0], rewrite=QueryRewrite(standard=standard, expanded=[]))
    assert results[0]['rerank_score'] == expected_score
    assert [call.args[0] for call in rerank.await_args_list] == calls
