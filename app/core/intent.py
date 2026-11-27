import logging
from typing import Literal

from pydantic import BaseModel

from app.core.llm import get_chat_model
from app.core.prompts import INTENT_CLASSIFY_PROMPT

logger = logging.getLogger(__name__)

Intent = Literal["物流", "订单", "商品咨询", "退款退货", "售后", "投诉", "闲聊"]


class _Intent(BaseModel):
    intent: Intent


async def classify(query: str, *, context: str = "") -> Intent:
    try:
        model = get_chat_model(temperature=0).with_structured_output(_Intent, method="json_mode")
        result = await (INTENT_CLASSIFY_PROMPT | model).ainvoke({"query": query, "context": context})
        if result is not None:
            return result.intent
    except Exception as exc:
        logger.warning("意图识别回退至闲聊（%s）", type(exc).__name__)
    return "闲聊"
