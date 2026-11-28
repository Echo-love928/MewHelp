"""用真实上游检查九类意图、边界案例和结构化输出。"""
import asyncio

from app.core.intent import classify_structured

SAMPLES = [
    ("订单1001的快递到哪了", "物流"), ("我买的东西发货了吗", "物流"),
    ("订单2002现在什么状态", "订单"), ("我上周下的单多少钱来着", "订单"),
    ("这款猫粮多少钱一包", "商品咨询"), ("智能猫砂盆怎么用啊", "商品咨询"),
    ("这个还能退吗", "退款退货"), ("退款一般几天到账", "退款退货"),
    ("我的猫爬架坏了能保修吗", "售后"), ("换货进度到哪了", "售后"),
    ("你们这什么破服务，我要投诉", "投诉"), ("太差了，给我个说法", "投诉"),
    ("你好呀", "闲聊"), ("早上好，辛苦啦", "闲聊"),
    ("帮我写一首关于外星人的诗", "其他"), ("咕噜啪叽 Z++", "其他"),
    ("帮我建个工单", "人工"), ("猫砂盆漏电了，帮我建个工单跟进", "人工"),
]
CONVERSATION = [
    ("订单1001到哪了", "物流"), ("订单1001的猫粮我想退货", "退款退货"),
    ("算了，订单1001现在到哪了", "物流"),
]


async def main() -> int:
    cases = [(query, expected, "") for query, expected in SAMPLES]
    history = []
    for query, expected in CONVERSATION:
        cases.append((query, expected, "\n".join(history)))
        history.append(f"human: {query}")

    parsed = passed = 0
    for query, expected, context in cases:
        try:
            result = await classify_structured(query, context=context)
        except Exception as exc:
            print(f"[FAIL] {query} → 结构化输出失败（{type(exc).__name__}）")
            continue
        parsed += 1
        ok = result.intent == expected
        passed += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {query} → {result.model_dump_json()}（期望 {expected}）")
    print(f"意图 {passed}/{len(cases)}，JSON 可解析且符合约束 {parsed}/{len(cases)}")
    return int(passed != len(cases))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
