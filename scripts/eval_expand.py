"""真实上游退款政策扩写评估。"""
import asyncio

from app.core.query_understanding import expand_queries

CASES = [
    ("蓝牙耳机还能申请退货吗", "蓝牙耳机"),
    ("猫粮质量问题能退款吗", "猫粮"),
    ("智能猫砂盆坏了怎么保修", "智能猫砂盆"),
]


async def main() -> int:
    passed = 0
    for query, product in CASES:
        result = await expand_queries(query)
        ok = len(result) == 3 and len(set(result)) == 3 and all(product in item for item in result)
        passed += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {query!r} → {result}")
    print(f"三条查询且保留商品 {passed}/{len(CASES)}")
    return int(passed != len(CASES))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
