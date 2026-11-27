"""通过 /api/agent 验证业务工具、知识引用和确定性出口。"""

import argparse
from uuid import uuid4

import httpx

SAMPLES = [
    ("订单 1001 的物流到哪了", ["query_order", "query_logistics"], [], False),
    ("退货政策是什么", [], [], True),
    ("邮费是多少", [], [], True),
    ("订单 2002 多少钱", ["query_order"], [], False),
    ("我要投诉，给我登记一下", [], ["transfer_human", "create_ticket"], False),
    ("今天天气怎么样", [], [], False),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    user_id = f"eval-{uuid4()}"
    passed = 0
    with httpx.Client(base_url=args.base_url, timeout=130, trust_env=False) as client:
        for message, expected, expected_actions, needs_citations in SAMPLES:
            try:
                response = client.post("/api/agent", json={"user_id": user_id, "message": message})
                response.raise_for_status()
                body = response.json()
                names = [call["name"] for call in body["tool_calls"]]
                actions = [action["type"] for action in body["suggested_actions"]]
                answer = body["answer"]
                ok = (bool(answer) and names == expected and actions == expected_actions
                      and all(run["ok"] for run in body["tool_results"])
                      and (not needs_citations or "[" in answer))
                print(f"[{'PASS' if ok else 'FAIL'}] {message} 工具={names} 动作={actions}", flush=True)
                print(f"    {answer}", flush=True)
                passed += ok
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                print(f"[FAIL] {message} 请求或响应异常（{exc}）", flush=True)
    print(f"\nAgent 接口 {passed}/{len(SAMPLES)} 通过")
    return int(passed != len(SAMPLES))


if __name__ == "__main__":
    raise SystemExit(main())
