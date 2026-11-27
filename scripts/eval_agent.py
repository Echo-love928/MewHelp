"""Compare real model tool selection with the annotated ch02 samples."""

import argparse
import json
from uuid import uuid4

import httpx

SAMPLES = [
    ("订单 1001 的物流到哪了", "query_logistics"),
    ("退货政策是什么", "query_faq"),
    ("邮费是多少", "query_faq"),
    ("iPhone 还有货吗", "query_product"),
    ("订单 2002 多少钱", "query_order"),
    ("我要投诉，给我登记一下", "create_ticket"),
    ("今天天气怎么样", None),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    user_id = f"eval-{uuid4()}"
    passed = 0
    with httpx.Client(base_url=args.base_url, timeout=130, trust_env=False) as client:
        for message, expected in SAMPLES:
            try:
                response = client.post("/api/agent", json={"user_id": user_id, "message": message})
                response.raise_for_status()
                body = response.json()
                calls = body["tool_calls"]
                names = {call["name"] for call in calls}
                results = body["tool_results"]
                answer = body["answer"]
                ok = names == ({expected} if expected else set()) and all(run["ok"] for run in results)
                note = ""
                if message == "邮费是多少":
                    faq = [json.loads(run["content"]) for run in results if run["name"] == "query_faq" and run["ok"]]
                    miss = all(not result["hits"] for result in faq) if faq else None
                    outcome = {None: "未验证", True: "是", False: "否"}[miss]
                    note = f" [漏召回={outcome}]"
                print(f"[{'PASS' if ok else 'FAIL'}] {message} 期望={expected or '无'} 实际={calls}{note}", flush=True)
                print(f"    {answer}", flush=True)
                passed += ok
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                print(f"[FAIL] {message} 请求或响应异常（{exc}）", flush=True)
    print(f"\n工具选择与执行 {passed}/{len(SAMPLES)} 通过")
    return int(passed != len(SAMPLES))


if __name__ == "__main__":
    raise SystemExit(main())
