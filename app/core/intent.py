import logging
from typing import Literal

from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from app.config import settings
from app.core.llm import get_chat_model
from app.core.prompts import INTENT_CLASSIFY_PROMPT

logger = logging.getLogger(__name__)

Intent = Literal["物流", "订单", "商品咨询", "退款退货", "售后", "投诉", "人工", "闲聊", "其他"]


class IntentResult(TypedDict):
    intent: Intent
    confidence: float


class IntentOutput(BaseModel, extra="forbid"):
    intent: Intent
    confidence: float = Field(strict=True, ge=0, le=1)


async def classify_structured(query: str, *, context: str = "") -> IntentOutput:
    # Cost mode is reserved for a later chapter. This path always uses the accuracy model.
    model = get_chat_model(temperature=0, model=settings.intent_model.strip() or None)
    output = model.with_structured_output(IntentOutput, method="json_mode")
    result = await (INTENT_CLASSIFY_PROMPT | output).ainvoke({"query": query, "context": context})
    if result is None:
        raise ValueError("意图模型返回空结果")
    return result


async def classify(query: str, *, context: str = "") -> IntentResult:
    try:
        result = await classify_structured(query, context=context)
        return {"intent": result.intent, "confidence": result.confidence}
    except Exception as exc:
        logger.warning("意图识别回退至其他（%s）", type(exc).__name__)
        return {"intent": "其他", "confidence": 0.0}
