"""用手写循环演示 Agent 如何根据上一轮工具结果选择下一步。"""

import argparse
import asyncio

from langchain_core.messages import HumanMessage, SystemMessage

from app.config import settings
from app.core.llm import get_chat_model
from app.core.prompts import AGENT_SYSTEM, FALLBACK_REPLY
from app.core.rag import format_evidence
from app.tools.engine import execute_tool_call
from app.tools.registry import get_all_specs


async def run_agent(query: str) -> str:
    specs = {name: spec for name, spec in (await get_all_specs()).items() if name != "submit_refund"}
    model = get_chat_model().bind_tools([spec.tool for spec in specs.values()])
    messages = [SystemMessage(AGENT_SYSTEM), HumanMessage(query)]
    for step in range(1, settings.max_agent_steps + 1):
        reply = await model.ainvoke(messages)
        if not reply.tool_calls:
            print(f"第 {step} 步收敛")
            return reply.text
        if step == settings.max_agent_steps:
            break
        messages.append(reply)
        for call in reply.tool_calls:
            name = call["name"]
            print(f"第 {step} 步调用 {name} {call['args']}")
            run = await execute_tool_call(call, conversation_id=None, specs=specs)
            if run.citations:
                run.tool_message.content = format_evidence(run.citations)
            messages.append(run.tool_message)
    print(f"达到 {settings.max_agent_steps} 步上限")
    return FALLBACK_REPLY


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", default="订单1001的物流到哪了")
    print(asyncio.run(run_agent(parser.parse_args().query)))
