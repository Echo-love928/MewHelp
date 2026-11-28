import logging

from fastapi import APIRouter, HTTPException
from sqlalchemy.exc import SQLAlchemyError

from app.api.chat import EventStreamResponse, graph_event_response
from app.db import repository
from app.graph import runtime
from app.schemas.actions import CreateRefundRequest, CreateRefundResponse, ResumeRequest
from app.schemas.agent import CreateTicketRequest, CreateTicketResponse
from app.tools.builtin.tickets import write_ticket

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/api/actions/create-ticket", response_model=CreateTicketResponse)
async def submit_ticket(req: CreateTicketRequest) -> CreateTicketResponse:
    try:
        if await repository.get_conversation(req.conversation_id) is None:
            raise HTTPException(status_code=404, detail="会话不存在")
        result = await write_ticket(**req.model_dump())
    except SQLAlchemyError as exc:
        logger.warning("工单写入失败（%s）", type(exc).__name__)
        raise HTTPException(status_code=503, detail="暂时无法创建工单，请稍后重试") from exc
    return CreateTicketResponse.model_validate(result)


@router.post("/api/actions/resume", response_class=EventStreamResponse)
async def resume_action(req: ResumeRequest) -> EventStreamResponse:
    return graph_event_response(runtime.stream_resume(
        req.conversation_id, req.order_id, confirmed=req.confirmed, user_id=req.user_id,
        interrupt_id=req.interrupt_id,
    ))


@router.post("/api/actions/create-refund", response_model=CreateRefundResponse)
async def create_refund_action(req: CreateRefundRequest) -> CreateRefundResponse:
    try:
        conversation = await repository.get_conversation(req.conversation_id)
        if conversation is None or (req.user_id is not None and conversation.user_id != req.user_id):
            raise HTTPException(status_code=404, detail="会话不存在")
        description = f"退款申请 订单号={req.order_id} 原因={req.reason}"
        ticket_no = await repository.create_ticket(req.conversation_id, description, "退款")
    except SQLAlchemyError as exc:
        logger.warning("退款单创建失败（%s）", type(exc).__name__)
        raise HTTPException(status_code=503, detail="暂时无法提交退款申请，请稍后重试") from exc
    return CreateRefundResponse(ticket_no=ticket_no)
