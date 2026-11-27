"""Check whether the configured upstream returns a structured tool call."""

import asyncio
from pathlib import Path
import sys

from langchain_core.tools import tool

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import settings
from app.core.llm import get_chat_model


@tool
def add(a: int, b: int) -> int:
    """把两个整数相加。"""
    return a + b


async def main() -> int:
    print(f"模型 {settings.chat_model}", flush=True)
    try:
        reply = await get_chat_model().bind_tools([add]).ainvoke(
            "请用工具计算 23 加 19 等于多少"
        )
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        print(f"NO-GO 上游请求失败（{type(exc).__name__}, status={status}）")
        return 1

    for call in reply.tool_calls:
        if call["name"] == "add" and call["args"] == {"a": 23, "b": 19} and call.get("id"):
            print(f"GO {call}")
            return 0

    print(f"NO-GO 未收到预期的结构化 add 调用，有效调用数 {len(reply.tool_calls)}")
    return 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
