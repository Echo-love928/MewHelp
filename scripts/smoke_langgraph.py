"""验证已安装版本的 async checkpointer、模型流和多模式事件形状。"""

import argparse
import asyncio
from typing import Annotated, TypedDict

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from app.core.llm import get_chat_model


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


async def main(offline: bool) -> None:
    model = FakeListChatModel(responses=["冒烟通过"]) if offline else get_chat_model(streaming=True)

    async def call_model(state: State) -> dict:
        return {"messages": [await model.ainvoke(state["messages"])]}

    async with AsyncSqliteSaver.from_conn_string(":memory:") as saver:
        await saver.setup()
        builder = StateGraph(State)
        builder.add_node("call_model", call_model)
        builder.add_edge(START, "call_model")
        builder.add_edge("call_model", END)
        graph = builder.compile(checkpointer=saver)
        config = {"configurable": {"thread_id": "smoke"}}
        seen = set()
        async for mode, payload in graph.astream(
            {"messages": [HumanMessage("用一句话介绍你自己")]},
            config, stream_mode=["messages", "updates"],
        ):
            seen.add(mode)
            if mode == "messages":
                message, metadata = payload
                assert metadata["langgraph_node"] == "call_model"
                if message.text:
                    print("MSG", metadata["langgraph_node"], message.text)
            else:
                assert "call_model" in payload
                print("UPD", list(payload))
        assert seen == {"messages", "updates"}
        assert len((await graph.aget_state(config)).values["messages"]) == 2
        print("OK", sorted(seen))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="使用本地模型替身验证框架接口")
    asyncio.run(main(parser.parse_args().offline))
