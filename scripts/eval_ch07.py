import asyncio
import re
from dataclasses import dataclass

from app.core.summarizer import summarize_dialog


@dataclass(frozen=True)
class Sample:
    name: str
    dialog: str
    required: tuple[str, ...]
    forbidden: tuple[str, ...] = ()
    old_summary: str = ""


SAMPLES = [
    Sample(
        "保留订单和诉求",
        "user: 早上好呀，我的订单 1001 里猫砂盆破了，想换新。\n"
        "assistant: 您好，请上传破损照片。我还没有提交换货申请。\nuser: 好的，谢谢你。",
        ("1001", "猫砂盆", "换", "照片"), ("早上好", "谢谢"),
    ),
    Sample(
        "缺失信息不编造",
        "user: 我找不到订单号。收到的猫抓板有裂缝，我想退款。\n"
        "assistant: 需要订单号才能核对这笔交易，目前还无法确认退款资格。",
        ("猫抓板", "裂", "退款", "订单号"), ("退款成功", "已提交"),
    ),
    Sample(
        "分段摘要只追加新事实",
        "user: 接着说刚才那个缺件问题。另外一笔订单 2448 的猫粮发错了，我希望换成原来下单的口味。\n"
        "assistant: 请提供 2448 的外包装照片，暂时无法确认能否换货。",
        ("2448", "猫粮", "换", "照片"), ("1726", "猫砂铲"),
        old_summary="用户反馈订单 1726 漏发猫砂铲，询问何时补发。",
    ),
]


async def main() -> int:
    passed = 0
    for sample in SAMPLES:
        try:
            summary = await summarize_dialog(sample.old_summary, sample.dialog)
            assert 20 <= len(summary) <= 250, "摘要长度超出样例范围"
            assert all(term in summary for term in sample.required), "遗漏关键事实"
            assert not any(term in summary for term in sample.forbidden), "保留了寒暄、旧事实或未发生的结果"
            assert set(re.findall(r"[0-9]+", summary)) <= set(re.findall(r"[0-9]+", sample.dialog)), "新增了数字实体"
        except AssertionError as error:
            print(f"FAIL {sample.name} — {error}")
        except Exception as error:
            print(f"FAIL {sample.name} — {type(error).__name__}")
        else:
            passed += 1
            print(f"PASS {sample.name} — {summary}")
    print(f"{passed}/{len(SAMPLES)} 通过")
    return int(passed != len(SAMPLES))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
