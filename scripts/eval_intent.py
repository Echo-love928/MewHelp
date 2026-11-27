"""用真实上游对七类单标签意图做标注评估。"""

import asyncio

from app.core.intent import classify

SAMPLES = [
    ("订单1001的快递到哪了", "物流"), ("我买的东西发货了吗", "物流"),
    ("订单2002现在什么状态", "订单"), ("我上周下的单多少钱来着", "订单"),
    ("这款猫粮多少钱一包", "商品咨询"), ("智能猫砂盆怎么用啊", "商品咨询"),
    ("我想退货", "退款退货"), ("退款一般几天到账", "退款退货"),
    ("我的猫爬架坏了能保修吗", "售后"), ("换货进度到哪了", "售后"),
    ("你们这什么破服务，我要投诉", "投诉"), ("太差了给我个说法", "投诉"),
    ("你好呀", "闲聊"), ("今天天气不错", "闲聊"),
]


async def main() -> int:
    results = await asyncio.gather(*(classify(query) for query, _ in SAMPLES))
    passed = 0
    for (query, expected), actual in zip(SAMPLES, results, strict=True):
        ok = actual == expected
        passed += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {query} → {actual}（期望 {expected}）")
    print(f"意图分类 {passed}/{len(SAMPLES)}")
    return int(passed != len(SAMPLES))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
