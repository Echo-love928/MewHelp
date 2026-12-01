import argparse
import asyncio
from datetime import datetime, timezone
from pathlib import Path

from filelock import FileLock

from app.config import settings
from app.core.confidence import compute_evidence_confidence
from app.core.flywheel_reports import CALIBRATION_NAME, REPORT_DIR, write_report
from app.kb import milvus_client
from scripts.eval_ch04 import load_hybrid_checkpoint, retrieve_hybrid_samples
from scripts.validate_eval_ch04 import DATASET, load_samples

ANSWERABLE = {"A_policy", "B_model", "C_colloquial"}
ABSENT = "D_absent"


def calibrate(samples: list[dict], hits: list[list[dict]], source: str, top_k: int) -> dict:
    scores = {bucket: [] for bucket in sorted(ANSWERABLE | {ABSENT})}
    for sample, ranked in zip(samples, hits, strict=True):
        scores[sample["bucket"]].append(compute_evidence_confidence(ranked).score)
    positive = sorted(value for bucket in ANSWERABLE for value in scores[bucket])
    negative = sorted(scores[ABSENT])
    if not positive or not negative:
        raise ValueError("校准集须同时有可答题和应拒答题")

    def distribution(values):
        percentiles = {f"p{n}": values[int((len(values) - 1) * n / 100)] for n in (25, 50, 75)}
        return {"count": len(values), "min": values[0], **percentiles, "max": values[-1]}

    scan = []
    for i in range(5, 96):
        threshold = i / 100
        tpr = sum(value >= threshold for value in positive) / len(positive)
        fpr = sum(value >= threshold for value in negative) / len(negative)
        scan.append({"threshold": threshold, "tpr": tpr, "fpr": fpr, "youden_j": tpr - fpr})
    best = max(scan, key=lambda row: round(row["youden_j"], 12))
    return {"run_at": datetime.now(timezone.utc).isoformat(), "data_source": source,
            "dataset": DATASET.name, "top_k": top_k,
            "distribution": {"answerable": distribution(positive), "absent": distribution(negative)},
            "recommended_threshold": best["threshold"], "youden_j": best["youden_j"],
            "scan": scan}


async def run(checkpoint: Path | None) -> None:
    samples = [sample for sample in load_samples() if sample["bucket"] in ANSWERABLE | {ABSENT}]
    top_k = settings.retrieval_top_k
    if checkpoint is not None:
        cached = load_hybrid_checkpoint(checkpoint, samples, top_k)
        if len(cached) != len(samples):
            raise ValueError(f"校准需要覆盖全部题目，已有快照 {len(cached)}/{len(samples)}")
        hits = [cached[sample["id"]] for sample in samples]
        source = "第 4 章真实检索快照"
    else:
        if not await asyncio.to_thread(milvus_client.count):
            raise RuntimeError("Milvus 集合暂无知识块，请先完成入库与向量化")
        hits = await retrieve_hybrid_samples(samples, top_k)
        source = "实时混合检索"
    report = calibrate(samples, hits, source, top_k)
    lines = [f"=== 证据置信度校准 · {source} · Top {top_k} ==="]
    for name, key in (("可答（A/B/C）", "answerable"), ("应拒（D）", "absent")):
        row = report["distribution"][key]
        values = " ".join(f"{metric}={row[metric]:.4f}" for metric in ("min", "p25", "p50", "p75", "max"))
        lines.append(f"{name} n={row['count']} {values}")
    lines += ["", "阈值    可答通过率    应拒放行率    Youden J"]
    lines.extend(f"{row['threshold']:4.2f}    {row['tpr']:10.3f}    {row['fpr']:10.3f}    {row['youden_j']:8.3f}"
                 for row in report["scan"])
    lines += ["", f"推荐阈值 {report['recommended_threshold']:.2f}（Youden J={report['youden_j']:.3f}）"]
    print("\n".join(lines))
    write_report(CALIBRATION_NAME, report, lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="对证据置信度阈值做 Youden J 校准")
    parser.add_argument("--checkpoint", type=Path, help="复算第 4 章保存过的真实检索结果")
    args = parser.parse_args()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with FileLock(REPORT_DIR / ".calibrate-confidence.lock", timeout=0):
        asyncio.run(run(args.checkpoint))


if __name__ == "__main__":
    main()
