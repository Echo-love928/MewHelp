from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy.exc import SQLAlchemyError

from app.config import settings
from app.core import jobs, retrieval
from app.db import repository
from app.kb import dualwrite, milvus_client
from app.main import app


@pytest.fixture
async def client():
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield client


@pytest.mark.parametrize("payload", [
    {"markdown": " ", "content_type": "policy"},
    {"markdown": "# A\n\n正文", "content_type": "other"},
    {"filename": "../../.env"},
    {"filename": "product-faq.md", "markdown": "混合输入", "content_type": "manual"},
    {"filename": "product-faq.md", "extra": "未知字段"},
])
async def test_preview_rejects_invalid_input(client, payload):
    assert (await client.post("/api/kb/preview", json=payload)).status_code == 400


@pytest.mark.mysql
async def test_preview_ingest_and_duplicate_preserve_same_section_blocks(client, db_session_factory):
    rows = "\n".join(f"| 商品{i} | 条款{i} |" for i in range(25))
    source = {"markdown": f"# 售后\n\n## 条款\n\n| 商品 | 说明 |\n| --- | --- |\n{rows}", "content_type": "policy"}
    initial = (await repository.knowledge_stats())["total"]
    preview = (await client.post("/api/kb/preview", json=source)).json()
    assert len(preview["chunks"]) >= 3
    assert not any(chunk["duplicate"] for chunk in preview["chunks"])
    assert (await repository.knowledge_stats())["total"] == initial

    first = (await client.post("/api/kb/ingest", json=source)).json()
    second = (await client.post("/api/kb/ingest", json=source)).json()
    assert first["chunks"] == preview["chunks"]
    assert first["inserted"] == second["skipped"] == len(preview["chunks"])
    assert second["inserted"] == 0
    assert all(chunk["duplicate"] for chunk in second["chunks"])


@pytest.mark.mysql
async def test_ingest_preserves_pending_when_embedding_fails(client, db_session_factory, monkeypatch):
    async def unavailable():
        raise RuntimeError("offline")

    monkeypatch.setattr(dualwrite, "vectorize_pending", unavailable)
    response = await client.post("/api/kb/ingest", json={
        "markdown": "# 新政策\n\n这是尚未向量化的正文。", "content_type": "policy", "vectorize": True,
    })
    assert response.status_code == 502
    assert response.json()["detail"]["inserted"] == 1
    assert "已入库 1 块" in response.json()["detail"]["message"]
    assert (await repository.list_recent_chunks())[0].vectorize_status == "pending"


async def test_admin_and_kb_overview_work_with_offline_dependencies(client, monkeypatch):
    async def unavailable():
        raise OSError("mysql offline")

    def milvus_unavailable():
        raise OSError("milvus offline")

    monkeypatch.setattr(repository, "knowledge_stats", unavailable)
    monkeypatch.setattr(repository, "staging_stats", unavailable)
    monkeypatch.setattr(repository, "list_recent_chunks", unavailable)
    monkeypatch.setattr(milvus_client, "count", milvus_unavailable)
    async def review_unavailable():
        raise SQLAlchemyError("mysql offline")

    monkeypatch.setattr(repository, "review_counts", review_unavailable)

    overview = (await client.get("/api/kb/overview")).json()
    assert overview["inventory"]["consistent"] is None
    assert len(overview["sources"]) == 4
    assert len(overview["jobs"]) == 6
    cards = (await client.get("/api/admin/overview")).json()["modules"]
    assert set(cards) == {"kb", "review", "observability", "topics", "acceptance", "rag-eval"}
    assert cards["kb"]["state"] == "unavailable"
    assert "MySQL 和 Milvus" in cards["kb"]["summary"]
    for route in ("/admin", "/kb", "/rag-eval", "/review", "/observability"):
        page = await client.get(route)
        assert page.status_code == 200
        assert "/static/admin.js" in page.text


async def test_jobs_reject_unknown_name_cross_origin_and_duplicate_run(client, monkeypatch, tmp_path):
    executable = str(tmp_path / "make")
    launched = []
    child = SimpleNamespace(poll=lambda: None)

    def fake_launch(argv, **kwargs):
        launched.append((argv, kwargs))
        return child

    monkeypatch.setattr(jobs, "LOG_DIR", tmp_path)
    monkeypatch.setattr(jobs, "_runs", {})
    monkeypatch.setattr(jobs.shutil, "which", lambda name: executable if name == "make" else None)
    monkeypatch.setattr(jobs.subprocess, "Popen", fake_launch)
    assert (await client.post("/api/jobs/unknown")).status_code == 404
    assert (await client.post("/api/jobs/kb-reset", headers={"Origin": "https://other.example"})).status_code == 403
    assert (await client.post("/api/jobs/kb-preview")).status_code == 202
    assert (await client.post("/api/jobs/kb-preview")).status_code == 409
    assert len(launched) == 1
    assert launched[0][0] == [executable, "kb-preview"]


def test_makefile_covers_job_whitelist():
    targets = (Path(__file__).resolve().parents[1] / "Makefile").read_text(encoding="utf-8").splitlines()
    for name, job in jobs.JOBS.items():
        target = job.argv[1] if job.argv[0] == "make" else name
        assert f"{target}:" in targets


async def test_dense_search_threshold(client, monkeypatch):
    async def fake_embed(question):
        assert question == "邮费是多少"
        return [1.0] * 1024

    monkeypatch.setattr(retrieval, "embed_query", fake_embed)
    monkeypatch.setattr(settings, "retrieval_min_score", 0.4)
    monkeypatch.setattr(milvus_client, "dense_search", lambda *_args: [
        {"id": 10, "score": 0.82, "question": "运费怎么算", "answer": "满 99 元包邮"},
        {"id": 11, "score": 0.39, "question": "怎样换货", "answer": "七天内申请"},
    ])
    response = await client.post("/api/kb/search", json={"query": "邮费是多少", "top_k": 2})
    assert [hit["id"] for hit in response.json()["hits"]] == [10]
    monkeypatch.setattr(settings, "retrieval_min_score", 0.9)
    response = await client.post("/api/kb/search", json={"query": "邮费是多少"})
    assert response.json()["hits"] == []
