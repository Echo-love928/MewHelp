import asyncio
import json

from app.core.flywheel import normalize_question
from app.kb.sources import ROOT_DIR

DATASET = ROOT_DIR / "tests" / "data" / "flywheel_samples.json"


async def validate() -> int:
    samples = json.loads(DATASET.read_text(encoding="utf-8"))
    passed = 0
    for index, sample in enumerate(samples, 1):
        try:
            result = await normalize_question(sample["raw_question"], sample["candidates"])
        except Exception as exc:
            print(f"样例 {index:02d} 失败（{type(exc).__name__}）", flush=True)
            continue
        match_ok = result.matched_question_id == sample["expect_match"]
        normalization_ok = all(keyword in result.normalized_question for keyword in sample["expect_keywords"])
        ok = match_ok and normalization_ok
        passed += ok
        print(f"样例 {index:02d} {'通过' if ok else '失败'} · {result.normalized_question} · "
              f"命中 {result.matched_question_id}（预期 {sample['expect_match']}）", flush=True)
    rate = passed / len(samples)
    print(f"{passed}/{len(samples)} 通过（{rate:.1%}），验收线 80%")
    return int(rate < 0.8)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(validate()))
