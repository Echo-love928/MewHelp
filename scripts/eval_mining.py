import asyncio
import json
from pathlib import Path

from app.kb.mining import extract_qa

SAMPLES = Path(__file__).resolve().parents[1] / "tests" / "data" / "mining_samples.json"


async def main() -> int:
    samples = json.loads(SAMPLES.read_text(encoding="utf-8"))
    passed = 0
    for sample in samples:
        pairs = await extract_qa([sample["conversation"]])
        if sample.get("expect_empty"):
            ok = not pairs
        else:
            ok = any(
                sample["expect_question_contains"] in pair.question
                and sample["expect_answer_contains"] in pair.answer
                for pair in pairs
            )
        passed += ok
        print(f"{'通过' if ok else '失败'} · 抽取问法 {[pair.question for pair in pairs]}")
    print(f"抽取符合预期 {passed}/{len(samples)}")
    return int(passed != len(samples))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
