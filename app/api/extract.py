import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from langchain_core.runnables import Runnable

from app.core.llm import get_chat_model
from app.core.prompts import EXTRACT_PROMPT
from app.schemas.extract import AfterSalesTicket, ExtractRequest

logger = logging.getLogger(__name__)
router = APIRouter()


def get_extractor() -> Runnable:
    model = get_chat_model()
    return EXTRACT_PROMPT | model.with_structured_output(AfterSalesTicket, method="json_schema")


@router.post("/api/extract", response_model=AfterSalesTicket)
async def extract(
    req: ExtractRequest, extractor: Annotated[Runnable, Depends(get_extractor)]
) -> AfterSalesTicket:
    try:
        result = await extractor.ainvoke({"text": req.text})
        ticket = AfterSalesTicket.model_validate(result)
    except Exception as exc:
        logger.warning("上游售后提取失败（%s）", type(exc).__name__)
        raise HTTPException(status_code=502, detail="上游模型暂时不可用，请稍后重试") from exc

    if ticket.order_id == "" or (ticket.order_id is not None and ticket.order_id not in req.text):
        ticket = ticket.model_copy(update={"order_id": None})
    return ticket
