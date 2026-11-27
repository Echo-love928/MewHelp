"""真实上游指代消解评估。"""
import asyncio

from langchain_core.messages import AIMessage, HumanMessage

from app.core.coref import resolve

CASES = [
    ("那它还能退吗", [HumanMessage("订单1001的物流到哪了"), AIMessage("订单1001已发货。")],
     ("1001", "退")),
    ("那这个还有库存吗", [HumanMessage("智能猫砂盆多少钱"), AIMessage("这款售价 99 元。")],
     ("智能猫砂盆", "库存")),
    ("订单2002什么时候发货？", [HumanMessage("订单1001还没到")], ()),
    ("那个能退吗", [HumanMessage("我有订单1001和订单2002")], ()),
    ("我要退款", [], ()),
]


async def main() -> int:
    passed = 0
    for query, history, required in CASES:
        result = await resolve(query, history)
        ok = all(word in result for word in required) if required else result == query
        passed += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {query!r} → {result!r}")
    print(f"指代消解 {passed}/{len(CASES)}")
    return int(passed != len(CASES))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
