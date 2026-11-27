from typing import Any
from uuid import uuid4

from sqlalchemy import select, update

from app.db import base
from app.db.models import Conversation, Faq, Message, Ticket


async def create_conversation(user_id: str) -> int:
    async with base.async_session.begin() as session:
        conversation = Conversation(user_id=user_id)
        session.add(conversation)
    return conversation.id


async def get_conversation(conversation_id: int) -> Conversation | None:
    async with base.async_session() as session:
        return await session.get(Conversation, conversation_id)


async def append_message(
    conversation_id: int,
    role: str,
    content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    tool_call_id: str | None = None,
) -> int:
    async with base.async_session.begin() as session:
        message = Message(
            conversation_id=conversation_id,
            role=role,
            content=content,
            tool_calls=tool_calls,
            tool_call_id=tool_call_id,
        )
        session.add(message)
    return message.id


async def list_messages(conversation_id: int) -> list[Message]:
    statement = select(Message).where(Message.conversation_id == conversation_id).order_by(Message.id)
    async with base.async_session() as session:
        return list(await session.scalars(statement))


async def search_faq(keyword: str) -> list[Faq]:
    statement = select(Faq).where(Faq.question.contains(keyword, autoescape=True)).order_by(Faq.id)
    async with base.async_session() as session:
        return list(await session.scalars(statement))


async def create_ticket(conversation_id: int, description: str, ticket_type: str) -> str:
    ticket_no = f"T{uuid4().hex[:31]}"
    async with base.async_session.begin() as session:
        # Lock the parent before inserting the child so parallel tickets for one
        # conversation acquire their foreign-key and update locks in one order.
        await session.execute(
            update(Conversation)
            .where(Conversation.id == conversation_id)
            .values(status="已转人工")
        )
        session.add(Ticket(
            ticket_no=ticket_no,
            conversation_id=conversation_id,
            description=description,
            ticket_type=ticket_type,
        ))
    return ticket_no
