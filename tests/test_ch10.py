from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.core import jobs, topic_artifacts as artifacts
from app.core.classifier_client import Classification, ClassifierResponse
from app.core.taxonomy import ID2LABEL, LABEL2ID, TOPIC_CLASSES, TOPICS, terminology_table
from app.db import base, repository
from app.db.models import Conversation, LowConfidenceQuestion, ReviewQueue
from app.db.schema import apply_topic_schema
from app.main import app
from scripts.ch10 import classify_pool
from scripts.ch10.corpus_lib import dedupe, redact, stratified_split


@pytest.fixture
async def topic_db(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(
                base.Base.metadata.create_all,
                tables=[Conversation.__table__, ReviewQueue.__table__, LowConfidenceQuestion.__table__],
            )
            await apply_topic_schema(connection)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        monkeypatch.setattr(base, "async_session", factory)
        yield factory
    finally:
        await engine.dispose()


async def seed(factory):
    async with factory.begin() as session:
        review = ReviewQueue(normalized_question="猫窝买大了想退", occurrence_count=2)
        session.add(review)
        await session.flush()
        questions = [
            LowConfidenceQuestion(raw_question="这窝大了", source="user_feedback", matched_review_id=review.id),
            LowConfidenceQuestion(raw_question="买大了咋退", source="self_check", matched_review_id=review.id),
            LowConfidenceQuestion(raw_question="从哪里看快递", source="retrieval_low_conf"),
        ]
        session.add_all(questions)
        await session.flush()
        return [row.id for row in questions]


def test_taxonomy_and_supplied_splits():
    assert len(set(TOPIC_CLASSES)) == len(TOPICS) == 17
    assert TOPIC_CLASSES[:5] == ("退换货", "物流", "尺码", "发票", "质量问题")
    for topic in TOPICS:
        assert ID2LABEL[LABEL2ID[topic.name]] == topic.name
        assert topic.boundary and topic.examples and topic.name in terminology_table()
    dataset = {name: artifacts.read_samples(artifacts.SUPPLIED / f"{name}.jsonl") for name in artifacts.SPLITS}
    artifacts.validate_splits(dataset)
    assert [len(rows) for rows in dataset.values()] == [2594, 161, 161]


def test_redaction_dedupe_and_stratification():
    text = redact("手机号 13812345678、订单号：AB2345678、QQ 12345678、mail@example.com，型号 MH-LP100")
    assert all(value not in text for value in ("13812345678", "AB2345678", "12345678", "mail@example.com"))
    assert "MH-LP100" in text
    assert dedupe([{"text": " 问题 ", "question_id": 1}, {"text": "问题", "question_id": 2}])[0]["question_ids"] == [1, 2]
    rows = [{"text": f"{label}例句 {i}", "labels": [label]} for label in TOPIC_CLASSES for i in range(20)]
    rows.extend({"text": f"多标签 {i}", "labels": ["退换货", "尺码"]} for i in range(10))
    splits = stratified_split(rows)
    assert {key: len(value) for key, value in splits.items()} == {"train": 280, "val": 35, "test": 35}
    artifacts.validate_splits(splits)
    splits["val"].append(splits["train"][0])
    with pytest.raises(ValueError, match="跨集文本重叠"):
        artifacts.validate_splits(splits)


def test_threshold_independent_labels_and_argmax():
    np = pytest.importorskip("numpy")
    from scripts.ch10.inference_lib import apply_threshold, names, threshold_scan

    scores = np.zeros((3, 17), dtype=np.float32)
    scores[0, [0, 2]] = [.51, .50]
    scores[1, 1] = .19
    scores[2, 4] = .61
    labels = apply_threshold(scores, .50)
    assert [names(row) for row in labels] == [["退换货", "尺码"], ["物流"], ["质量问题"]]
    scan = threshold_scan(scores, labels)
    assert len(scan) == 9 and max(scan, key=lambda row: row["micro_f1"])["threshold"] == .30


async def test_distribution_questions_paging_and_idempotent_writes(topic_db):
    first, second, raw = await seed(topic_db)
    assert [row["question_id"] for row in await repository.list_unclassified_questions()] == [first, second]
    assert (await repository.list_pool_texts())[-1]["text"] == "从哪里看快递"
    rows = [{"question_id": first, "labels": ["尺码", "退换货"]}, {"question_id": second, "labels": ["尺码"]},
            {"question_id": raw, "labels": ["物流"]}]
    assert await repository.insert_topic_classifications(rows) == 3
    assert await repository.insert_topic_classifications(rows) == 0
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        dist = (await client.get("/api/topics/distribution")).json()
        topics = {entry["label"]: entry for entry in dist["classes"]}
        assert dist["total"] == 3 and len(topics) == 17
        assert topics["尺码"] == {"label": "尺码", "count": 2, "samples": ["猫窝买大了想退"]}
        response = await client.get("/api/topics/questions", params={"label": "尺码", "page": 2, "size": 1})
        assert response.status_code == 200
        page = response.json()
        assert (page["total"], page["pages"], page["page"]) == (2, 2, 2)
        item = page["items"][0]
        assert item["labels"] == ["尺码", "退换货"] and item["occurrence_count"] == 2
        assert item["normalized"] and item["review_status"] == "待审" and item["raw_question"] == "这窝大了"
        response = await client.get("/api/topics/questions", params={"label": "物流"})
        fallback = response.json()["items"][0]
        assert not fallback["normalized"] and fallback["text"] == fallback["raw_question"]
        assert (await client.get("/api/topics/questions", params={"label": "未知类目"})).status_code == 400


async def test_pool_minimum_force_and_empty(topic_db, tmp_path, monkeypatch):
    await seed(topic_db)
    requested = []

    @asynccontextmanager
    async def local_client():
        yield None

    async def predict(_, texts):
        requested.extend(texts)
        return ClassifierResponse(threshold=0.5, model_id="test", results=[
            Classification(labels=["尺码", "退换货"], scores={label: float(label in {"尺码", "退换货"})
                                                              for label in TOPIC_CLASSES})
            for _ in texts
        ])

    monkeypatch.setattr(classify_pool, "client", local_client)
    monkeypatch.setattr(classify_pool, "classify", predict)
    monkeypatch.setattr(classify_pool, "DATA", tmp_path)
    monkeypatch.setattr(classify_pool, "REPORTS", tmp_path)
    assert (await classify_pool.run())["status"] == "below_batch"
    report = await classify_pool.run(force=True)
    assert (report["written"], report["unique_texts"]) == (2, 1)
    assert requested == ["猫窝买大了想退"]
    assert (await classify_pool.run(force=True))["status"] == "empty"
    assert artifacts.read_json(tmp_path / "classify_run.json")["written"] == 0


async def test_missing_artifacts_and_routes(topic_db, tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts, "ROOT", tmp_path)
    monkeypatch.setattr(artifacts, "DATA", tmp_path)
    for name in ("SUPPLIED", "DATASET", "MODEL", "ONNX", "REPORTS"):
        monkeypatch.setattr(artifacts, name, tmp_path / name.lower())

    async def offline():
        return {"online": False}

    monkeypatch.setattr("app.core.classifier_client.service_status", offline)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        overview = (await client.get("/api/acceptance/overview")).json()
        assert overview["total"] == 9 and all(block["status"] == "missing" for block in overview["blocks"])
        assert (await client.get("/api/acceptance/errors")).json()["errors"] == []
        assert (await client.get("/api/acceptance/data")).json()["dataset"]["clean"] is False
        for path in ("/topics", "/topics/questions", "/acceptance", "/acceptance/eval",
                     "/acceptance/data", "/acceptance/errors"):
            assert (await client.get(path)).status_code == 200
        assert (await client.post("/api/acceptance/classify", json={"text": "   "})).status_code == 422


async def test_fixed_job_allowlist_and_conflicts(tmp_path, monkeypatch):
    names = [name for name in jobs.JOBS if name.startswith(("ch10-", "classifier-", "classify-pool"))]
    makefile = (Path(__file__).resolve().parents[1] / "Makefile").read_text(encoding="utf-8")
    for name in names:
        executable, target, *_ = jobs.JOBS[name].argv
        assert executable == "make" and f"\n{target}:\n" in makefile

    class Running:
        def poll(self):
            return None

    monkeypatch.setattr(jobs, "LOG_DIR", tmp_path)
    monkeypatch.setattr(jobs, "_runs", {"classify-pool": jobs.Run(Running())})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.post("/api/jobs/unknown")).status_code == 404
        assert (await client.post("/api/jobs/classify-pool")).status_code == 409
        assert (await client.post("/api/jobs/classify-pool-force")).status_code == 409
        assert (await client.get("/api/jobs/ch10-train")).json()["state"] == "idle"


@pytest.mark.mysql
async def test_supplied_mysql_ddl_and_duplicate_write(db_session_factory):
    first, _, _ = await seed(db_session_factory)
    rows = [{"question_id": first, "labels": ["退换货", "尺码"]}]
    assert await repository.insert_topic_classifications(rows) == 1
    assert await repository.insert_topic_classifications(rows) == 0
