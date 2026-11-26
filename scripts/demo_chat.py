"""实时显示两轮 SSE 对话，核对第二轮能复述首轮姓名和商品。"""

import argparse
import json
from uuid import uuid4

import httpx


def stream_turn(client: httpx.Client, session_id: str, message: str) -> str:
    print(f"\n用户：{message}", flush=True)
    deltas: list[str] = []
    with client.stream("POST", "/api/chat", json={"session_id": session_id, "message": message}) as response:
        response.raise_for_status()
        if not response.headers.get("content-type", "").startswith("text/event-stream"):
            raise ValueError("响应缺少 SSE Content-Type")

        for line in response.iter_lines():
            if not line:
                continue
            print(line, flush=True)
            if line == "event: error":
                raise ValueError("服务端返回 SSE 错误事件")
            if line == "data: [DONE]":
                if len(deltas) < 2:
                    raise ValueError("该轮回复少于两个流式片段")
                return "".join(deltas)
            if line.startswith("data: "):
                deltas.append(json.loads(line.removeprefix("data: "))["delta"])

    raise ValueError("SSE 流提前结束，未收到 [DONE]")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    session_id = f"demo-{uuid4()}"

    try:
        with httpx.Client(base_url=args.base_url, timeout=90, trust_env=False) as client:
            stream_turn(client, session_id, "我叫王小明，昨天买了你们的智能猫砂盆。")
            reply = stream_turn(client, session_id, "还记得我叫什么、买了什么吗？")
        if "王小明" not in reply or "智能猫砂盆" not in reply:
            raise ValueError("第二轮回复没有复述首轮的姓名和商品")
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        print(f"\n[FAIL] {exc}")
        return 1

    print("\n[PASS] 两轮流式回复和上下文检查通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
