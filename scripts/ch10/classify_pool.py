"""Classify normalized questions from the flywheel and persist the batch atomically."""

import argparse
import asyncio
from collections import Counter

from filelock import AsyncFileLock

from app.core.classifier_client import classify, client
from app.core.topic_artifacts import DATA, MAX_BATCH, REPORTS, now, write_json
from app.db import repository


async def run(min_batch: int = 10, force: bool = False) -> dict:
    DATA.mkdir(parents=True, exist_ok=True)
    async with AsyncFileLock(DATA / ".classified-pool.lock", timeout=0):
        report = {"ran_at": now(), "status": "failed", "pending": 0, "written": 0, "counts": {}}
        try:
            pending = await repository.list_unclassified_questions()
            report["pending"] = len(pending)
            if not pending:
                report["status"] = "empty"
            elif len(pending) < min_batch and not force:
                report["status"] = "below_batch"
            else:
                texts = list(dict.fromkeys(row["text"] for row in pending))
                by_text = {}
                model_id = None
                async with client() as connection:
                    for offset in range(0, len(texts), MAX_BATCH):
                        batch = texts[offset:offset + MAX_BATCH]
                        result = await classify(connection, batch)
                        if model_id is not None and result.model_id != model_id:
                            raise ValueError("归类期间分类器模型已切换，请重新执行")
                        model_id = result.model_id
                        by_text.update((text, row.labels) for text, row in zip(batch, result.results, strict=True))
                rows = [{"question_id": row["question_id"], "labels": by_text[row["text"]]} for row in pending]
                written = await repository.insert_topic_classifications(rows)
                counts = Counter(label for row in rows for label in row["labels"])
                report.update(status="done", written=written, counts=dict(counts), model_id=model_id,
                              unique_texts=len(texts))
        except Exception as exc:
            report["error"] = f"{type(exc).__name__}：{exc}"
            raise
        finally:
            write_json(REPORTS / "classify_run.json", report)
    print(f"待归类 {report['pending']} 条，写入 {report['written']} 条，状态 {report['status']}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-batch", type=int, default=10)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.min_batch < 1:
        parser.error("--min-batch 必须大于 0")
    asyncio.run(run(args.min_batch, args.force))
