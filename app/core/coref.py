import logging

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from app.core.llm import get_chat_model
from app.core.prompts import COREF_REWRITE_SYSTEM

logger = logging.getLogger(__name__)


async def resolve(query: str, history: list[BaseMessage]) -> str:
    if not history:
        return query
    try:
        response = await get_chat_model(temperature=0).ainvoke([
            SystemMessage(COREF_REWRITE_SYSTEM), *history, HumanMessage(query),
        ])
        return response.text.strip() or query
    except Exception as exc:
        logger.warning("指代消解沿用原句（%s）", type(exc).__name__)
        return query
