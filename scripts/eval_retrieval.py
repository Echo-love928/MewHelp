import asyncio
import json
from pathlib import Path

from app.core.retrieval import search_knowledge

SAMPLES = Path(__file__).resolve().parents[1] / "tests" / "data" / "retrieval_samples.json"


async def main() -> int:
    samples = json.loads(SAMPLES.read_text(encoding="utf-8"))
    passed = 0
    shipping_passed = False
    for sample in samples:
        hits = await search_knowledge(sample["query"], strategy="vector")
        top = hits[0] if hits else None
        ok = bool(top) and sample["expect_answer_contains"] in top["answer"]
        passed += ok
        if sample["query"] == "邮费是多少":
            shipping_passed = ok
        result = f"{top['question']} ({top['score']:.3f})" if top else "无命中"
        print(f"{'通过' if ok else '失败'} · {sample['query']} → {result}")
    print(f"Top-1 召回正确 {passed}/{len(samples)}")
    return int(not shipping_passed or passed / len(samples) < 0.8)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
