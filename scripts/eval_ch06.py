"""通过真实 API 和检查点验证意图漂移、政策检索与订单选择。"""
import argparse
import asyncio
import json
from uuid import uuid4

import httpx
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from app.config import settings


async def main(base_url: str, checkpoint_db: str) -> int:
    user_id = f"eval-ch06-{uuid4().hex}"
    async with (httpx.AsyncClient(base_url=base_url, timeout=180, trust_env=False) as client,
                AsyncSqliteSaver.from_conn_string(checkpoint_db) as saver):
        async def state(cid):
            checkpoint = await saver.aget({"configurable": {"thread_id": str(cid)}})
            assert checkpoint is not None, "未找到检查点，请核对 --checkpoint-db"
            return checkpoint["channel_values"]

        async def agent(message, cid=None):
            response = await client.post("/api/agent", json={
                "user_id": user_id, "message": message, "conversation_id": cid,
            })
            response.raise_for_status()
            body = response.json()
            return body, await state(body["conversation_id"])

        async def drift():
            first, first_state = await agent("订单1001的快递到哪了？")
            cid = first["conversation_id"]
            _, refund = await agent("那我想把它退了", cid)
            _, final = await agent("算了，它现在到哪了？", cid)
            actual = [turn["intent"] for turn in (first_state, refund, final)]
            assert actual == ["物流", "退款退货", "物流"], actual
            assert "1001" in refund["resolved_query"] and "1001" in final["resolved_query"]
            assert refund["route"] == "refund_flow" and refund["order_id"] == "1001"
            assert final["route"] == "business" and not final["order_id"]
            return str(actual)

        async def other():
            body, current = await agent("请帮我写一首关于外星人的诗")
            assert current["intent"] == "其他" and current["route"] == "fallback_script"
            assert body["answer"] and not body["tool_calls"]
            return f"confidence={current['intent_confidence']}"

        async def policy():
            first, _ = await agent("订单2002的商品是什么？")
            body, refund = await agent("这个能退吗", first["conversation_id"])
            assert "2002" in refund["resolved_query"] and refund["order_id"] == "2002"
            trace = refund["trace"]["retrieve_policy"]
            assert len(trace["queries"]) == 3 and trace["hits"] > 0 and refund["evidence"]
            assert body["answer"] and body["interrupt"] is None
            return f"订单 {refund['order_id']}，政策证据 {len(refund['citations'])} 条"

        async def selection():
            body, _ = await agent("我要退款")
            choices = body["interrupt"]
            assert len(choices) >= 2 and not body["answer"]
            cid = body["conversation_id"]
            order_id = choices[0]["order_id"]
            response = await client.post("/api/actions/resume", json={
                "user_id": user_id, "conversation_id": cid, "order_id": order_id,
            })
            response.raise_for_status()
            assert "event: error" not in response.text and "data: [DONE]" in response.text
            events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]
            assert any(event.get("event") == "citations" and event["items"] for event in events)
            assert any(event.get("delta") for event in events)
            assert events[-1] == {"event": "done", "conversation_id": cid}
            assert (await state(cid))["order_id"] == order_id
            return f"订单 {order_id} 同一会话续跑完成"

        checks = [
            ("多轮意图与指代", drift), ("其他意图", other),
            ("指代补全与强制检索", policy), ("选单中断与续跑", selection),
        ]
        failures = 0
        for label, check in checks:
            try:
                print(f"[PASS] {label}：{await check()}")
            except Exception as exc:
                failures += 1
                print(f"[FAIL] {label}：{type(exc).__name__} {exc}")
    return int(bool(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--checkpoint-db", default=settings.checkpointer_db_path)
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main(args.base_url, args.checkpoint_db)))
