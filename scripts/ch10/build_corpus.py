"""Build the reviewable corpus from redacted pool questions and simulated examples."""

import argparse
import asyncio
import random
from collections import Counter

from filelock import AsyncFileLock

from app.core.taxonomy import TOPIC_CLASSES
from app.core.topic_artifacts import DATA, write_jsonl, write_text
from app.db import repository
from scripts.ch10.corpus_lib import batches, dedupe, redact
from scripts.ch10.prelabel import CorpusModel, bounded_map, ordered_labels, prelabel_batch
from scripts.ch10.validate_golden import validate


async def simulate(model: CorpusModel, counts: Counter, seen: set[str], target: int) -> list[dict]:
    simulated = []
    deficits = {label: max(0, target - counts[label]) for label in TOPIC_CLASSES}
    flavors = (
        ("multi", "含两个或以上明确且独立的诉求，必须有多个标签", 0.15),
        ("dialect", "自然方言或较强口语，只写一个诉求", 0.15),
        ("typo", "带一个常见而可辨认的错别字，只写一个诉求", 0.10),
        ("plain", "自然客服问法，只写一个诉求，覆盖多种猫用品", 1.0),
    )
    for kind, instruction, ratio in flavors:
        for label in TOPIC_CLASSES:
            if kind == "multi" and label == "其他":
                continue
            quota = min(max(0, target - counts[label]), round(deficits[label] * ratio))
            attempts = 0
            while quota and attempts < 3 + (quota + 11) // 12:
                attempts += 1
                count = min(quota, 12)
                recent = [row["text"] for row in simulated[-20:]]
                for row in await model.generate(label, instruction, count, recent):
                    text = redact(row.text)
                    try:
                        labels = ordered_labels(row.labels)
                    except ValueError:
                        continue
                    valid_style = (len(labels) > 1) == (kind == "multi")
                    if not text or text in seen or label not in labels or not valid_style:
                        continue
                    seen.add(text)
                    counts.update(labels)
                    simulated.append({"text": text, "labels": labels, "origin": "simulated", "style": kind})
                    quota -= 1
                    if not quota:
                        break
            if quota:
                print(f"「{label}」{kind} 风格还差 {quota} 条")
    if remaining := {label: target - counts[label] for label in TOPIC_CLASSES if counts[label] < target}:
        raise ValueError(f"模拟语料未补足：{remaining}")
    return simulated


def review_markdown(rows: list[dict]) -> str:
    def line(row: dict) -> str:
        text = row["text"].replace("\n", " ")
        return f"- {text} → {'、'.join(row['labels'])}"

    real = [row for row in rows if row["origin"] == "real"]
    simulated = [row for row in rows if row["origin"] == "simulated"]
    rng = random.Random(42)
    output = ["# 语料标注抽审", "", "核对下列问题与标签。修正 corpus_labeled.jsonl 后再运行重建数据集。", "",
              "## 真实问题（去重后全量）", "", *[line(row) for row in real], "", "## 模拟问题（按类目抽样）"]
    for label in TOPIC_CLASSES:
        candidates = [row for row in simulated if label in row["labels"]]
        output += ["", f"### {label}", "", *[line(row) for row in rng.sample(candidates, min(5, len(candidates)))]]
    return "\n".join(output) + "\n"


async def main(target: int) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    async with AsyncFileLock(DATA / ".corpus.lock", timeout=0):
        upstream = CorpusModel()
        if not await validate(upstream):
            raise SystemExit("黄金样例未过线，批量预标已停止")
        pool = await repository.list_pool_texts()
        raw = [{"question_id": row["question_id"], "text": redact(row["text"]), "origin": "real"} for row in pool]
        write_jsonl(DATA / "corpus_raw.jsonl", raw)
        clean = dedupe(raw)

        async def correct(group: list[dict]) -> list[dict]:
            texts = [row["text"] for row in group]
            rewritten = await upstream.rewrite(texts, "只修正电商客服问题中的错别字和乱格式，保留语义及口语风格。")
            return [{**row, "before": row["text"], "text": redact(text)}
                    for row, text in zip(group, rewritten, strict=True)]

        corrected = [row for part in await bounded_map(correct, batches(clean)) for row in part]
        write_jsonl(DATA / "corpus_clean.jsonl", corrected)
        deduped = dedupe(corrected)
        predictions = await prelabel_batch([row["text"] for row in deduped], upstream)
        real = [{**row, "labels": labels} for row, labels in zip(deduped, predictions, strict=True)]
        counts = Counter(label for row in real for label in row["labels"])
        simulated = await simulate(upstream, counts, {row["text"] for row in real}, target)
        labeled = real + simulated
        write_text(DATA / "sample_review.md", review_markdown(labeled))
        write_jsonl(DATA / "corpus_labeled.jsonl", labeled)
        print(f"真实问题 {len(real)} 条，模拟问题 {len(simulated)} 条。请复核 {DATA / 'sample_review.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-per-topic", type=int, default=100)
    args = parser.parse_args()
    if args.target_per_topic < 1:
        parser.error("--target-per-topic 必须大于 0")
    asyncio.run(main(args.target_per_topic))
