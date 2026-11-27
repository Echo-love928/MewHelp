import logging

from fastapi import APIRouter, HTTPException
from sqlalchemy.exc import SQLAlchemyError

from app.api.chat import validate_token_budget
from app.core import agent
from app.schemas.agent import AgentRequest, AgentResponse, ToolCallView, ToolResultView

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/api/agent", response_model=AgentResponse)
async def run_agent(req: AgentRequest) -> AgentResponse:
    validate_token_budget(req.message)
    try:
        result = await agent.run_agent_turn(req.user_id, req.message, req.conversation_id)
    except agent.ConversationNotFound as exc:
        raise HTTPException(status_code=404, detail="会话不存在") from exc
    except SQLAlchemyError as exc:
        logger.warning("数据库错误（%s）", type(exc).__name__)
        raise HTTPException(status_code=503, detail="数据库暂时不可用，请稍后重试") from exc
    except Exception as exc:
        logger.warning("上游对话失败（%s）", type(exc).__name__)
        raise HTTPException(status_code=502, detail="上游模型暂时不可用，请稍后重试") from exc

    return AgentResponse(
        conversation_id=result.conversation_id,
        answer=result.answer,
        tool_calls=[ToolCallView.model_validate(call) for call in result.tool_calls],
        tool_results=[ToolResultView(
            tool_call_id=run.tool_call_id, name=run.name, ok=run.ok, content=run.tool_message.text
        ) for run in result.tool_runs],
    )
