import argparse
import asyncio
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Set
from datetime import datetime
from pathlib import Path
from statistics import fmean
from zoneinfo import ZoneInfo

from filelock import FileLock, Timeout

from app.config import settings
from app.core import retrieval
from app.core.embeddings import embed_query
from app.core.prompts import RAG_REFUSAL
from app.core.query_understanding import understand
from app.core.rag import assess_evidence, citations_for, retrieval_failure
from app.core.rag_evaluation import (
    REPORT_DIR, TIMEOUT, atomic_write, generate_answer, judge_coverage, judge_faithfulness,
)
from app.db import repository
from app.kb import milvus_client
from scripts.validate_eval_ch04 import BUCKETS, GRADED_BUCKETS, load_samples, matches, norm, section_groups

K = 10
RECALL_K = 5
RETRIEVAL_CONCURRENCY = 8
GENERATION_CONCURRENCY = 3
STRATEGIES = retrieval.STRATEGIES


def retrieval_scores(sample: dict, hits: list[dict], *, recall_k: int = RECALL_K) -> dict[str, float]:
    ranks = [next((n for n, hit in enumerate(hits, 1) if matches(hit.get("section_path", ""), group)), None)
             for group in section_groups(sample)]
    return {
        f"recall_at_{recall_k}": fmean(rank is not None and rank <= recall_k for rank in ranks),
        "mrr": fmean(1 / rank if rank is not None else 0 for rank in ranks),
    }


async def retrieve_hybrid_samples(samples: list[dict], top_k: int = K) -> list[list[dict]]:
    """Retrieve one strategy for jobs that do not need the full four-way comparison."""
    active = asyncio.Semaphore(RETRIEVAL_CONCURRENCY)
    completed = 0

    async def search(sample):
        nonlocal completed
        async with active:
            hits = await retrieval.search_knowledge(sample["query"], top_k, strategy="hybrid_rerank")
            completed += 1
            if completed % 20 == 0 or completed == len(samples):
                print(f"混合检索进度 {completed}/{len(samples)}", flush=True)
            return hits

    return await asyncio.gather(*(search(sample) for sample in samples))


def load_hybrid_checkpoint(path: Path, samples: list[dict], top_k: int = K) -> dict[str, list[dict]]:
    if top_k != K:
        raise ValueError(f"第 4 章检索快照固定为 Top {K}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))["hits"]
        hits = {sample["id"]: data[sample["id"]]["hybrid_rerank"] for sample in samples
                if "hybrid_rerank" in data.get(sample["id"], {})}
        if not hits or any(not isinstance(rows, list) or len(rows) > K for rows in hits.values()):
            raise ValueError("快照行格式不正确")
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise ValueError("快照缺失、格式异常或未覆盖当前评估题") from exc
    return hits


def evidence_coverage(sample: dict, hits: list[dict]) -> float:
    answers = [norm(hit["answer"]) for hit in hits]
    return fmean(any(norm(point) in answer for answer in answers) for point in sample["expect_points"])


def _mean(values: list) -> float | None:
    return fmean(values) if values else None


class Evaluation:
    def __init__(self, samples: list[dict], report_dir: Path):
        self.samples = samples
        self.report_dir = report_dir
        self.notes: list[str] = []
        self.failures: Counter[str] = Counter()
        self.failure_statuses: Counter[str] = Counter()
        self.failed_items: list[dict] = []
        self.generation_blocker: int | None = None

    def log(self, message: str) -> None:
        self.notes.append(message)
        print(message, flush=True)

    def failure(self, stage: str, sample_id: str, exc: Exception, strategy: str | None = None) -> None:
        self.failures[stage] += 1
        status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
        self.failed_items.append({"stage": stage, "id": sample_id, "strategy": strategy,
                                  "state": "failed", "error": type(exc).__name__, "status": status})
        if status:
            self.failure_statuses[f"{stage} HTTP {status}"] += 1
        if self.failures[stage] <= 3:
            self.log(f"{stage} {sample_id} 跳过（{type(exc).__name__}{f' {status}' if status else ''}）")
        if stage in {"生成", "证据自评", "忠实度裁判", "答案覆盖裁判"} and status in {401, 402, 403}:
            if self.generation_blocker is None:
                self.log(f"GLM 返回 HTTP {status}，停止后续模型请求并保留已完成的指标。")
            self.generation_blocker = status

    def model_skipped(self, stage: str, sample_id: str, strategy: str) -> None:
        self.failed_items.append({"stage": stage, "id": sample_id, "strategy": strategy,
                                  "state": "skipped", "error": "GenerationBlocked", "status": self.generation_blocker})

    def save(self, report: dict) -> None:
        report["meta"]["failures"] = dict(self.failures)
        report["meta"]["failure_statuses"] = dict(self.failure_statuses)
        report["meta"]["failed_items"] = self.failed_items
        if self.generation_blocker:
            report["meta"]["generation_blocker"] = self.generation_blocker
        atomic_write(self.report_dir / "rag_eval.txt", "\n".join(self.notes) + "\n")
        atomic_write(self.report_dir / "rag_eval.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    async def retrieve(self) -> dict[str, dict]:
        active = asyncio.Semaphore(RETRIEVAL_CONCURRENCY)
        completed = 0

        async def search(sample):
            nonlocal completed
            async with active:
                query = sample["query"]
                vector, rewrite = await asyncio.gather(embed_query(query), understand(query), return_exceptions=True)
                hits = {}
                for strategy in STRATEGIES:
                    try:
                        dense = None
                        if strategy in ("vector", "hybrid") or (
                            strategy == "hybrid_rerank" and not isinstance(rewrite, Exception) and rewrite.standard == query
                        ):
                            if isinstance(vector, Exception):
                                raise vector
                            dense = vector
                        if strategy == "hybrid_rerank" and isinstance(rewrite, Exception):
                            raise rewrite
                        hits[strategy] = await retrieval.search_knowledge(
                            query, K, strategy=strategy, vector=dense,
                            rewrite=rewrite if strategy == "hybrid_rerank" else None,
                        )
                    except Exception as exc:
                        self.failure(f"检索/{strategy}", sample["id"], exc, strategy)
                completed += 1
                if completed % 20 == 0 or completed == len(self.samples):
                    self.log(f"检索进度 {completed}/{len(self.samples)}")
                return sample["id"], hits

        return dict(await asyncio.gather(*(search(sample) for sample in self.samples)))

    def summarize_retrieval(self, all_hits: dict) -> tuple[dict, dict]:
        retrieval_report, coverage_report = {}, {}
        for strategy in STRATEGIES:
            by_bucket = defaultdict(list)
            ev_by_bucket = defaultdict(list)
            for sample in self.samples:
                hits = all_hits[sample["id"]].get(strategy)
                if sample["should_refuse"] or sample.get("annotation_issue") or hits is None:
                    continue
                scores = retrieval_scores(sample, hits)
                coverage = evidence_coverage(sample, hits)
                for bucket in (sample["bucket"], "overall"):
                    by_bucket[bucket].append(scores)
                    ev_by_bucket[bucket].append(coverage)
            retrieval_report[strategy] = {
                bucket: {metric: _mean([entry[metric] for entry in by_bucket[bucket]])
                         for metric in ("recall_at_5", "mrr")} | {"n": len(by_bucket[bucket])}
                for bucket in (*GRADED_BUCKETS, "overall")
            }
            coverage_report[strategy] = {bucket: _mean(ev_by_bucket[bucket]) for bucket in (*GRADED_BUCKETS, "overall")}
            self.log(f"{strategy}: {retrieval_report[strategy]['overall']}，证据覆盖 {coverage_report[strategy]['overall']}")
        return retrieval_report, coverage_report

    async def generate(self, all_hits: dict, report: dict, *, coverage_only: Set[tuple[str, str]] = frozenset()) -> dict | None:
        active = asyncio.Semaphore(GENERATION_CONCURRENCY)
        answer_scores = defaultdict(lambda: defaultdict(list))
        faithful_scores = defaultdict(list)
        refusals, cases = [], []
        completed = 0
        work = [(sample, strategy) for sample in self.samples if not sample.get("annotation_issue")
                for strategy in (STRATEGIES if not sample["should_refuse"] else ("hybrid_rerank",))
                if strategy in all_hits[sample["id"]]]

        async def one(sample, strategy):
            nonlocal completed
            async with active:
                id, query, bucket = sample["id"], sample["query"], sample["bucket"]
                phase = "生成"
                try:
                    hits = all_hits[id][strategy]
                    citations = citations_for(hits)
                    low_score = strategy == "hybrid_rerank" and retrieval_failure(hits)
                    if sample["should_refuse"] and low_score:
                        refusals.append(True)
                        return
                    if self.generation_blocker:
                        self.model_skipped("证据自评" if sample["should_refuse"] else "生成", id, strategy)
                        return
                    if sample["should_refuse"]:
                        phase = "证据自评"
                        source, _reason = await asyncio.wait_for(assess_evidence(query, hits), TIMEOUT)
                        refusals.append(source is not None)
                        return
                    phase = "生成"
                    answer = await generate_answer(query, citations) if hits else RAG_REFUSAL
                    try:
                        score = await judge_coverage(query, sample["expect_points"], answer) if hits else 0
                        answer_scores[strategy][bucket].append(score)
                    except Exception as exc:
                        self.failure("答案覆盖裁判", id, exc, strategy)
                    if strategy == "hybrid_rerank" and not low_score and (id, strategy) not in coverage_only:
                        phase = "证据自评"
                        if self.generation_blocker:
                            self.model_skipped(phase, id, strategy)
                            return
                        source, _reason = await asyncio.wait_for(assess_evidence(query, hits), TIMEOUT)
                        if source is not None:
                            return
                        phase = "忠实度裁判"
                        try:
                            faith = await judge_faithfulness(query, answer, citations)
                            faithful_scores[bucket].append(faith.faithful)
                            if not faith.faithful:
                                case = dict(eval_id=id, bucket=bucket, query=query, strategy=strategy, answer=answer,
                                            reason=faith.reason, citations=citations, judge_model=settings.rag_chat_model)
                                cases.append(case)
                                try:
                                    await repository.upsert_faith_case(**case)
                                except Exception as exc:
                                    self.failure("台账写入", id, exc, strategy)
                        except Exception as exc:
                            self.failure("忠实度裁判", id, exc, strategy)
                except Exception as exc:
                    self.failure(phase, id, exc, strategy)
                finally:
                    completed += 1
                    if completed % 25 == 0 or completed == len(work):
                        self.log(f"生成和裁判进度 {completed}/{len(work)}")
                        report["generation"] = summarize()
                        self.save(report)

        def summarize():
            if not answer_scores and not faithful_scores and not refusals:
                return None
            return {
                "answer_coverage": {
                    strategy: {bucket: _mean(answer_scores[strategy][bucket]) for bucket in GRADED_BUCKETS} | {
                        "overall": _mean([score for scores in answer_scores[strategy].values() for score in scores]),
                    } for strategy in STRATEGIES
                },
                "answer_counts": {strategy: {bucket: len(answer_scores[strategy][bucket]) for bucket in GRADED_BUCKETS}
                                  for strategy in STRATEGIES},
                "faithfulness": {bucket: _mean(faithful_scores[bucket]) for bucket in GRADED_BUCKETS},
                "faithfulness_n": sum(map(len, faithful_scores.values())),
                "refusal_rate": _mean(refusals), "refusal_n": len(refusals),
                "faithfulness_cases": sorted(cases, key=lambda case: (case["bucket"], int(case["eval_id"][1:]))),
                "completed": completed, "scheduled": len(work),
            }

        await asyncio.gather(*(one(sample, strategy) for sample, strategy in work))
        return summarize()


async def main(args) -> None:
    samples = load_samples()
    if args.limit_per_bucket:
        samples = [row for bucket in BUCKETS for row in [s for s in samples if s["bucket"] == bucket][:args.limit_per_bucket]]
    report_dir = REPORT_DIR / "sample" if args.limit_per_bucket else REPORT_DIR
    evaluation = Evaluation(samples, report_dir)
    knowledge_size = await asyncio.to_thread(milvus_client.count)
    if not knowledge_size:
        raise SystemExit("Milvus 集合没有知识块，请先建库并向量化")
    flagged = [dict(id=s["id"], reason=s["annotation_issue"]) for s in samples if s.get("annotation_issue")]
    evaluation.log(f"RAG 评估 {len(samples)} 题，知识库 {knowledge_size} 块，争议标注 {len(flagged)} 题")
    hits_path = report_dir / ".retrieval_checkpoint.json"
    stamp = hashlib.sha256(json.dumps({"samples": samples, "knowledge_size": knowledge_size,
                                      "embed_model": settings.embed_model, "rerank_model": settings.rerank_model,
                                      "judge_model": settings.rag_chat_model}, sort_keys=True).encode()).hexdigest()
    hits = None
    if args.resume_retrieval:
        try:
            checkpoint = json.loads(hits_path.read_text(encoding="utf-8"))
            if checkpoint.get("stamp") == stamp:
                hits = checkpoint["hits"]
                evaluation.log("使用上一轮的检索证据快照")
        except (OSError, ValueError):
            pass
    if hits is None:
        hits = await evaluation.retrieve()
        atomic_write(hits_path, json.dumps({"stamp": stamp, "hits": hits}, ensure_ascii=False))
    retrieval_report, evidence_report = evaluation.summarize_retrieval(hits)
    best_strategy = max((strategy for strategy in STRATEGIES if retrieval_report[strategy]["overall"]["mrr"] is not None),
                        key=lambda strategy: retrieval_report[strategy]["overall"]["mrr"], default=None)
    best = None if best_strategy is None else dict(strategy=best_strategy, mrr=retrieval_report[best_strategy]["overall"]["mrr"])
    colloquial = [retrieval_report[s]["C_colloquial"]["mrr"] for s in ("hybrid_rerank", "vector")]
    report = {
        "meta": {"dataset_size": len(samples), "graded_size": len(samples) - len(flagged),
                 "bucket_sizes": dict(Counter(s["bucket"] for s in samples)), "knowledge_chunks": knowledge_size,
                 "embed_model": settings.embed_model, "rerank_model": settings.rerank_model,
                 "judge_model": settings.rag_chat_model, "run_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                 "recall_k": RECALL_K, "evidence_k": K, "annotation_issues": flagged,
                 "rerank_min_score": settings.rerank_min_score, "answer_coverage_protocol": "四策略使用同一生成与评分口径"},
        "retrieval": retrieval_report, "evidence_coverage": evidence_report, "generation": None, "best": best,
        "colloquial_mrr_gain": colloquial[0] - colloquial[1] if None not in colloquial else None,
        "generation_state": "skipped" if args.retrieval_only else "running",
    }
    evaluation.save(report)
    if not args.retrieval_only:
        try:
            report["generation"] = await evaluation.generate(hits, report)
            if report["generation"] is None:
                report["generation_state"] = "unavailable"
            else:
                incomplete = any(evaluation.failures[stage] for stage in (
                    "生成", "证据自评", "忠实度裁判", "答案覆盖裁判",
                ))
                report["generation_state"] = "partial" if incomplete else "finished"
        except Exception as exc:
            report["generation_state"] = "unavailable"
            evaluation.failure("生成段", "overall", exc)
        if report["generation"]:
            generation = report["generation"]
            evaluation.log(f"答案覆盖度：{ {s: x['overall'] for s, x in generation['answer_coverage'].items()} }")
            evaluation.log(f"忠实度：{generation['faithfulness']}，库外拒答率 {generation['refusal_rate']}（{generation['refusal_n']} 题）")
    evaluation.log(f"报告已写入 {report_dir}")
    evaluation.save(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="运行 ch04 四策略 RAG 评估")
    parser.add_argument("--limit-per-bucket", type=int, choices=range(1, 61), metavar="1..60")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--resume-retrieval", action="store_true", help="复用当前评估集的上一次检索证据快照")
    options = parser.parse_args()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    lock_path = REPORT_DIR / (".sample.lock" if options.limit_per_bucket else ".eval.lock")
    try:
        with FileLock(lock_path, timeout=0):
            asyncio.run(main(options))
    except Timeout:
        raise SystemExit("已有同类 RAG 评估在运行") from None
