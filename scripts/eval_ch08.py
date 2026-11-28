"""通过真实客服 API、模型、MCP 和 MySQL 验证第 8 章样例。"""

import argparse
import asyncio
import json
from uuid import uuid4

import httpx
from sqlalchemy import select

from app.db import base
from app.db.models import Ticket, ToolAuditLog


async def main(base_url: str) -> int:
    user_id = f"eval-ch08-{uuid4().hex}"
    async with httpx.AsyncClient(base_url=base_url, timeout=120, trust_env=False) as client:
        async def post(path, data):
            response = await client.post(path, json={"user_id": user_id, **data})
            response.raise_for_status()
            assert "event: error" not in response.text and "data: [DONE]" in response.text, response.text
            return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]

        async def chat(message, cid=None):
            return await post("/api/chat", {"message": message, "conversation_id": cid})

        def answer(events):
            return "".join(event.get("delta", "") for event in events)

        def preview(events):
            frame = events[-1]
            assert frame.get("kind") == "confirm_ticket", events
            assert frame["preview"]["ticket_type"] in {"售后", "投诉", "咨询"}
            assert "漏电" in frame["preview"]["description"]
            return frame

        async def resume(frame, confirmed):
            return await post("/api/actions/resume", {
                "conversation_id": frame["conversation_id"], "confirmed": confirmed,
                "interrupt_id": frame["interrupt_id"],
            })

        async def records(cid):
            async with base.async_session() as session:
                tickets = list(await session.scalars(select(Ticket).where(Ticket.conversation_id == cid)))
                audits = list(await session.scalars(
                    select(ToolAuditLog).where(ToolAuditLog.conversation_id == cid).order_by(ToolAuditLog.id)
                ))
                return tickets, audits

        async def confirm_flow():
            first = await chat("帮我建个工单")
            cid = first[-1]["conversation_id"]
            assert first[-1]["event"] == "done" and not (await records(cid))[0], first
            assert any(word in answer(first) for word in ("描述", "什么", "问题", "情况")), first
            frame = preview(await chat("猫砂盆漏电", cid))
            assert not (await records(cid))[0]
            reply = answer(await resume(frame, True))
            tickets, audits = await records(cid)
            assert len(tickets) == 1 and tickets[0].ticket_no in reply, reply
            assert any(row.tool_name == "create_ticket" and row.status == "成功" for row in audits)
            return "缺描述时先追问，用户确认后收到工单号"

        async def cancel_flow():
            frame = preview(await chat("猫砂盆漏电了，帮我建工单让人工跟进。"))
            reply = answer(await resume(frame, False))
            tickets, audits = await records(frame["conversation_id"])
            assert not tickets and "取消" in reply, reply
            assert any(row.tool_name == "create_ticket" and row.status == "权限拒绝" for row in audits)
            return "用户取消后无工单，审计为权限拒绝"

        async def logistics_flow():
            events = await chat("订单1001的快递到哪了？")
            _, audits = await records(events[-1]["conversation_id"])
            logistics = next(row for row in audits if row.tool_name == "query_logistics")
            assert logistics.status == "成功" and logistics.mcp_server == "logistics", logistics.error_message
            status = json.loads(logistics.result_summary)["status"]
            assert status in answer(events), events
            return f"调用物流 MCP 并返回中文状态「{status}」"

        failed = 0
        checks = (("工单确认", confirm_flow), ("工单取消", cancel_flow), ("物流查询", logistics_flow))
        for label, check in checks:
            try:
                print(f"[PASS] {label} · {await check()}", flush=True)
            except Exception as exc:
                failed += 1
                print(f"[FAIL] {label} · {type(exc).__name__} {exc}", flush=True)
        print(f"第 8 章样例 {len(checks) - failed}/{len(checks)}")
        return int(bool(failed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    raise SystemExit(asyncio.run(main(parser.parse_args().base_url)))
