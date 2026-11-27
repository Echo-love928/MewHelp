"""Verify the installed LangGraph interrupt and resume contract without services."""
import asyncio
from importlib.metadata import version
from typing import TypedDict

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class State(TypedDict, total=False):
    order_id: str


PAYLOAD = {"type": "select_order", "orders": [{"order_id": "1001"}]}


async def select_order(state: State) -> State:
    return {"order_id": interrupt(PAYLOAD)}


async def main() -> None:
    print("LangGraph", version("langgraph"))
    try:
        await select_order({})
    except RuntimeError as exc:
        assert "outside of a runnable context" in str(exc)
        print("Direct call: interrupt requires a runnable context")
    else:
        raise AssertionError("interrupt did not raise")

    async with AsyncSqliteSaver.from_conn_string(":memory:") as saver:
        builder = StateGraph(State)
        builder.add_node(select_order)
        builder.add_edge(START, "select_order")
        builder.add_edge("select_order", END)
        graph = builder.compile(checkpointer=saver)

        config = {"configurable": {"thread_id": "invoke"}}
        state = await graph.ainvoke({}, config)
        assert state["__interrupt__"][0].value == PAYLOAD
        assert (await graph.ainvoke(Command(resume="1001"), config))["order_id"] == "1001"
        print("Invoke: __interrupt__[0].value; Command resumes on the same thread")

        config = {"configurable": {"thread_id": "stream"}}
        stream_modes = ["messages", "updates"]
        updates = [data async for mode, data in graph.astream({}, config, stream_mode=stream_modes)
                   if mode == "updates"]
        pending = next(update["__interrupt__"] for update in updates if "__interrupt__" in update)
        assert pending[0].value == PAYLOAD
        assert (await graph.aget_state(config)).interrupts[0].value == PAYLOAD
        updates = [data async for mode, data in graph.astream(
            Command(resume="1001"), config, stream_mode=stream_modes,
        ) if mode == "updates"]
        assert {"select_order": {"order_id": "1001"}} in updates
        print("Stream: updates.__interrupt__[0].value; checkpoint.interrupts; resumed node update")


if __name__ == "__main__":
    asyncio.run(main())
