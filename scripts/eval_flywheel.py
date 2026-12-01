import argparse
import asyncio
from collections import Counter
from pathlib import Path
from statistics import fmean

from filelock import FileLock

from app.config import settings
from app.core.confidence import compute_evidence_confidence
from app.core.flywheel_reports import METRIC_LABELS, REPORT_DIR
from app.core.rag import check_sufficient, citations_for
from app.core.rag_evaluation import atomic_write, generate_answer, judge_faithfulness
from app.db import base, repository
from app.db.models import EVAL_TRIGGERS
from app.kb import milvus_client
from scripts.eval_ch04 import GENERATION_CONCURRENCY, K, load_hybrid_checkpoint, retrieval_scores, retrieve_hybrid_samples
from scripts.validate_eval_ch04 import load_samples


async def measure(samples: list[dict], ranked_results: list[list[dict]]) -> dict:
    active = asyncio.Semaphore(GENERATION_CONCURRENCY)
    counts = Counter()
    failures = []
    completed = 0

    async def assess(sample, hits):
        nonlocal completed
        async with active:
            hits = hits[:settings.retrieval_top_k]
            stage = "证据自评"
            try:
                score = compute_evidence_confidence(hits).score
                refused = not hits or score < settings.evidence_confidence_threshold
                if not refused:
                    source, _ = await check_sufficient(sample["query"], hits)
                    refused = source is not None
                if sample["should_refuse"]:
                    return "refusal_rate", refused
                if refused:
                    counts["answerable_refused"] += 1
                    return None, None
                citations = citations_for(hits)
                stage = "生成"
                reply = await generate_answer(sample["query"], citations)
                stage = "忠实度裁判"
                verdict = await judge_faithfulness(sample["query"], reply, citations)
                return "faithfulness", verdict.faithful
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                if not sample["should_refuse"]:
                    counts["answerable_failed"] += 1
                failures.append({"id": sample["id"], "stage": stage, "error": type(exc).__name__, "status": status})
                print(f"{stage} {sample['id']} 失败（{type(exc).__name__}{f' HTTP {status}' if status else ''}）", flush=True)
                return None, None
            finally:
                completed += 1
                if completed % 20 == 0 or completed == len(samples):
                    print(f"自评与生成进度 {completed}/{len(samples)}", flush=True)

    retrieval_metrics = []
    results = {"faithfulness": [], "refusal_rate": []}
    for sample, hits in zip(samples, ranked_results, strict=True):
        if not sample["should_refuse"]:
            retrieval_metrics.append(retrieval_scores(sample, hits[:K], recall_k=K))
    generation = await asyncio.gather(*(assess(sample, hits) for sample, hits in zip(samples, ranked_results, strict=True)))
    for metric, value in generation:
        if metric:
            results[metric].append(value)
    report = {metric: round(fmean(row[metric] for row in retrieval_metrics), 4)
              for metric in ("recall_at_10", "mrr")}
    report.update({metric: round(fmean(values), 4) if values else None for metric, values in results.items()})
    if counts["answerable_failed"] and not results["faithfulness"]:
        raise RuntimeError("本轮未取得生成评分，请检查上游模型及证据阈值")
    report.update(faithfulness_n=len(results["faithfulness"]), refusal_n=len(results["refusal_rate"]),
                  answerable_refused=counts["answerable_refused"],
                  failure_count=len(failures), failed_items=sorted(failures, key=lambda item: item["id"]),
                  evidence_confidence_threshold=settings.evidence_confidence_threshold)
    return report


def render_trend(runs: list) -> list[str]:
    lines = ["=== 飞轮评估趋势（最新在上） ===", "轮次 | 时间 | 触发 | 题数 | " + " | ".join(METRIC_LABELS.values())]
    for index, run in enumerate(runs):
        previous = runs[index + 1].metrics if index + 1 < len(runs) else {}
        cells = [f"#{run.id}", str(run.created_at), run.triggered_by, str(run.dataset_size)]
        for key in METRIC_LABELS:
            current, older = run.metrics.get(key), previous.get(key)
            cell = "—" if current is None else f"{current:.4f}"
            if current is not None and older is not None:
                cell += " ↑" if current > older else " ⚠↓" if current < older else " →"
            cells.append(cell)
        lines.append(" | ".join(cells))
    if runs:
        metrics = runs[0].metrics
        if metrics.get("retrieval_source"):
            lines.append(f"最新一轮证据来源：{metrics['retrieval_source']}，生成与裁判模型：{metrics['answer_model']}。")
        if missing := metrics.get("retrieval_missing"):
            lines.append(f"快照缺失 {len(missing)} 题：{'、'.join(missing)}。")
        lines.append(f"最新一轮评分样本：忠实度 {metrics.get('faithfulness_n', '—')}，拒答率 {metrics.get('refusal_n', '—')}，"
                     f"上游失败 {metrics.get('failure_count', '—')}。")
    return lines


async def run(triggered_by: str, checkpoint: Path | None = None) -> None:
    try:
        samples = [sample for sample in load_samples() if not sample.get("annotation_issue")]
        top_k = max(K, settings.retrieval_top_k)
        missing = []
        if checkpoint is not None:
            cached = load_hybrid_checkpoint(checkpoint, samples, top_k)
            missing = [sample["id"] for sample in samples if sample["id"] not in cached]
            samples = [sample for sample in samples if sample["id"] in cached]
            ranked_results = [cached[sample["id"]] for sample in samples]
            source = "第 4 章真实检索快照"
        else:
            if not await asyncio.to_thread(milvus_client.count):
                raise RuntimeError("Milvus 集合暂无知识块，请先完成入库与向量化")
            ranked_results = await retrieve_hybrid_samples(samples, top_k)
            source = "实时混合检索"
        if not any(not sample["should_refuse"] for sample in samples) or not any(sample["should_refuse"] for sample in samples):
            raise ValueError("评估须同时覆盖可答与应拒题")
        print(f"评估 {len(samples)} 题，证据来源 {source}，生成与裁判模型 {settings.rag_chat_model}", flush=True)
        metrics = await measure(samples, ranked_results)
        metrics.update(retrieval_source=source, answer_model=settings.rag_chat_model, retrieval_missing=missing)
        await repository.insert_eval_run(triggered_by, len(samples), metrics)
        lines = render_trend(await repository.list_eval_runs(10))
        print("\n".join(lines))
        atomic_write(REPORT_DIR / "eval_trend.txt", "\n".join(lines) + "\n")
    finally:
        await base.engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="运行第 9 章自动评估并保存趋势")
    parser.add_argument("--triggered-by", choices=EVAL_TRIGGERS, default="手动")
    parser.add_argument("--checkpoint", type=Path, help="复用第 4 章检索快照，重新运行生成与忠实度裁判")
    args = parser.parse_args()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with FileLock(REPORT_DIR / ".eval-flywheel.lock", timeout=0):
        asyncio.run(run(args.triggered_by, args.checkpoint))


if __name__ == "__main__":
    main()
