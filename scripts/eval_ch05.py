"""通过已启动的真实服务、checkpoint 和 MySQL 验证第 5 章的五个场景。"""

import argparse
import asyncio
import json
from uuid import uuid4

import httpx
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from sqlalchemy import select

from app.config import settings
from app.core.prompts import CHITCHAT_REPLY, FALLBACK_REPLY
from app.db import base, repository
from app.db.models import LowConfidenceQuestion, Ticket
from app.tools.builtin.orders import query_order


async def ticket_numbers(cid: int) -> list[str]:
    async with base.async_session() as session:
        return list(await session.scalars(select(Ticket.ticket_no).where(Ticket.conversation_id == cid)))


async def main(url: str, checkpoint_db: str) -> int:
    user_id = f"eval-ch05-{uuid4().hex}"
    async with (httpx.AsyncClient(base_url=url, timeout=160, trust_env=False) as client,
                AsyncSqliteSaver.from_conn_string(checkpoint_db) as saver):

        async def agent(message, cid=None):
            response = await client.post("/api/agent", json={
                "user_id": user_id, "message": message, "conversation_id": cid,
            })
            response.raise_for_status()
            body = response.json()
            snapshot = await saver.aget({"configurable": {"thread_id": str(body["conversation_id"])}})
            assert snapshot is not None, "未找到对应 checkpoint，请检查 --checkpoint-db"
            return body, snapshot["channel_values"]["trace"]

        async def knowledge():
            body, trace = await agent("电子发票一般多久能开出来？")
            assert trace["route"] == "knowledge" and trace["forced_rag"]
            assert trace["confidence"] == "strong" and "[" in body["answer"]
            question = "ZZ-1654 型电动车动力电池支持高速快充吗？额定电压多少？"
            weak, trace = await agent(question)
            assert trace["route"] == "knowledge" and trace["forced_rag"]
            assert trace["confidence"] == "weak" and trace.get("steps", 0) == 0
            assert weak["answer"] == FALLBACK_REPLY
            async with base.async_session() as session:
                raw_question = await session.scalar(select(LowConfidenceQuestion.raw_question).where(
                    LowConfidenceQuestion.conversation_id == weak["conversation_id"],
                ))
            assert raw_question == question
            return "强证据生成并附引用，弱证据生成前兜底并落池"

        async def business():
            body, trace = await agent("订单1001的物流到哪了")
            assert trace["route"] == "business" and not trace.get("forced_rag")
            assert any(run["name"] == "query_logistics" and run["ok"] for run in body["tool_results"])
            return "业务路调用 query_logistics"

        async def complaint():
            response = await client.post("/api/chat", json={"user_id": user_id, "message": "我要投诉，你们太差了"})
            response.raise_for_status()
            events = [json.loads(line[6:]) for line in response.text.splitlines()
                      if line.startswith("data: ") and line != "data: [DONE]"]
            actions = next(event["items"] for event in events if event.get("event") == "actions")
            cid = next(event["conversation_id"] for event in events if event.get("event") == "done")
            assert [item["type"] for item in actions] == ["transfer_human", "create_ticket"]
            assert not any(event.get("event") == "tool" for event in events)
            assert await ticket_numbers(cid) == []
            followup, _ = await agent("你好呀", cid)
            assert followup["conversation_id"] == cid and not followup["suggested_actions"]
            assert await ticket_numbers(cid) == []
            result = await client.post("/api/actions/create-ticket", json={
                "conversation_id": cid, "ticket_type": "投诉", "description": "第 5 章验收工单",
            })
            result.raise_for_status()
            assert await ticket_numbers(cid) == [result.json()["ticket_no"]]
            assert (await repository.get_conversation(cid)).status == "进行中"

            mixed, trace = await agent("先查订单1001金额，再创建咨询工单，描述是想核对账单。")
            assert trace["route"] == "business" and trace["steps"] > 1
            assert mixed["interrupt"]["type"] == "confirm_ticket" and not mixed["suggested_actions"]
            assert mixed["interrupt"]["preview"]["ticket_type"] == "咨询"
            proposals = [call for call in mixed["tool_calls"] if call["name"] == "create_ticket"]
            assert len(proposals) == 1 and await ticket_numbers(mixed["conversation_id"]) == []
            return "投诉两动作、业务工单提议收敛，确认提交后才写工单"

        async def chitchat():
            body, trace = await agent("你好呀")
            assert trace["route"] == "fallback_script" and trace.get("steps", 0) == 0
            assert body["answer"] == CHITCHAT_REPLY and not body["tool_calls"]
            return "固定答复，Agent 零步"

        async def react():
            body, trace = await agent("我手机尾号1001那个订单发货没？现在到哪了？")
            calls = body["tool_calls"]
            wanted = (await query_order.ainvoke({"order_id": "1001"}))["tracking_no"]
            assert [call["name"] for call in calls][:2] == ["query_order", "query_logistics"], calls
            assert calls[1]["args"]["tracking_no"] == wanted and trace["steps"] > 1
            assert all(result["ok"] for result in body["tool_results"])
            return f"订单结果驱动物流查询，Agent {trace['steps']} 步"

        checks = (knowledge, business, complaint, chitchat, react)
        results = await asyncio.gather(*(check() for check in checks), return_exceptions=True)
        failed = 0
        for i, result in enumerate(results, 1):
            ok = isinstance(result, str)
            failed += not ok
            print(f"[{'PASS' if ok else 'FAIL'}] 验收 {i} {result!s}" +
                  ("" if ok else f" ({type(result).__name__})"))
    await base.engine.dispose()
    return int(bool(failed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--checkpoint-db", default=settings.checkpointer_db_path)
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main(args.base_url, args.checkpoint_db)))
