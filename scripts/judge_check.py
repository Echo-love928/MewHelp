import asyncio

from app.core.rag_evaluation import judge_faithfulness
from app.db import repository


async def check() -> int:
    cases = [case for case in await repository.resolved_faith_cases() if case.citations]
    agreed = graded = failed = 0
    for case in cases:
        expected_faithful = case.status == "无需解决"
        for attempt in range(2):
            try:
                verdict = await judge_faithfulness(case.query, case.answer, case.citations)
                break
            except Exception as exc:
                if attempt == 1:
                    print(f"{case.eval_id} 调用失败（{type(exc).__name__}）")
                    verdict = None
        if verdict is None:
            failed += 1
            continue
        graded += 1
        correct = verdict.faithful == expected_faithful
        agreed += correct
        print(f"{case.eval_id} {'一致' if correct else '不一致'}，人工={expected_faithful} 裁判={verdict.faithful}：{verdict.reason}")
    if not cases:
        print("台账暂无带证据快照的已处置个案")
        return 0
    print(f"一致率 {agreed}/{graded}，调用失败 {failed}")
    return int(bool(failed or agreed != graded))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(check()))
