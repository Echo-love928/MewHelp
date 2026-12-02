"""Check exact label-set agreement before prelabeling the real question pool."""

import asyncio
from pathlib import Path

from app.core.topic_artifacts import REPORTS, now, read_samples, write_json, write_text
from scripts.ch10.prelabel import CorpusModel, prelabel_batch

GOLDEN = Path(__file__).with_name("golden_samples.jsonl")
PASS_RATE = 0.8


async def validate(model: CorpusModel | None = None) -> bool:
    samples = read_samples(GOLDEN)
    predicted = await prelabel_batch([row["text"] for row in samples], model)
    failures = [{"text": row["text"], "gold": row["labels"], "pred": guess}
                for row, guess in zip(samples, predicted, strict=True) if set(row["labels"]) != set(guess)]
    hits = len(samples) - len(failures)
    rate = hits / len(samples)
    report = {"ran_at": now(), "total": len(samples), "hits": hits, "rate": rate,
              "pass_line": PASS_RATE, "passed": rate >= PASS_RATE, "failures": failures}
    summary = f"黄金样例 {len(samples)} 条，标签集合完全一致 {hits} 条，通过率 {rate:.1%}（红线 {PASS_RATE:.0%}）"
    details = [f"- {row['text']}：标准 {'、'.join(row['gold'])}，预标 {'、'.join(row['pred'])}"
               for row in failures]
    write_text(REPORTS / "golden_report.md", "\n".join(["# 黄金样例闸", "", summary, "", *details, ""]))
    write_json(REPORTS / "golden_report.json", report)
    print(summary)
    return report["passed"]


if __name__ == "__main__":
    raise SystemExit(0 if asyncio.run(validate()) else 1)
