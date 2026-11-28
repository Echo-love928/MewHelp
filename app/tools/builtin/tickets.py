import asyncio
from typing import Annotated

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import InjectedToolArg, tool
from pydantic import StringConstraints

from app.config import settings
from app.db import repository
from app.schemas.agent import TicketDescription, TicketType
from app.tools import registry


async def write_ticket(
    conversation_id: int, description: str, ticket_type: TicketType, *, operation_id: str | None = None,
) -> dict:
    if operation_id:
        ticket_no = await repository.create_ticket(conversation_id, description, ticket_type, tool_call_id=operation_id)
    else:
        ticket_no = await repository.create_ticket(conversation_id, description, ticket_type)
    return {"ticket_no": ticket_no, "status": "待处理"}


@tool
async def create_ticket(
    description: Annotated[TicketDescription, StringConstraints(pattern=r"\S")],
    ticket_type: TicketType,
    conversation_id: Annotated[int, InjectedToolArg],
    config: RunnableConfig,
) -> dict:
    """创建人工跟进工单。仅在用户明确要求建工单或人工跟进时发起。描述只概括用户给出的事实和诉求，具体问题缺失时先追问。类别选售后、投诉或咨询。系统会先向用户展示预览并等待确认。"""
    if settings.demo_ticket_delay_seconds > 0:
        await asyncio.sleep(settings.demo_ticket_delay_seconds)
    return await write_ticket(
        conversation_id, description, ticket_type,
        operation_id=config.get("configurable", {}).get("tool_operation_id"),
    )


registry.register(registry.spec_from_langchain_tool(
    create_ticket, source="builtin", inject_conversation=True,
))
