import logging

from fastapi import APIRouter, HTTPException
from sqlalchemy.exc import SQLAlchemyError

from app.db import repository
from app.schemas.agent import CreateTicketRequest, CreateTicketResponse
from app.tools.business import create_ticket

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/api/actions/create-ticket", response_model=CreateTicketResponse)
async def submit_ticket(req: CreateTicketRequest) -> CreateTicketResponse:
    try:
        if await repository.get_conversation(req.conversation_id) is None:
            raise HTTPException(status_code=404, detail="会话不存在")
        result = await create_ticket.ainvoke(req.model_dump())
    except SQLAlchemyError as exc:
        logger.warning("工单写入失败（%s）", type(exc).__name__)
        raise HTTPException(status_code=503, detail="暂时无法创建工单，请稍后重试") from exc
    return CreateTicketResponse.model_validate(result)
