import logging

from fastapi import APIRouter, HTTPException
from sqlalchemy.exc import SQLAlchemyError

from app.api.chat import validate_token_budget
from app.graph import runtime
from app.schemas.agent import AgentRequest, AgentResponse

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/api/agent", response_model=AgentResponse)
async def run_agent(req: AgentRequest) -> AgentResponse:
    validate_token_budget(req.message)
    try:
        result = await runtime.run_turn(req.user_id, req.message, req.conversation_id)
    except runtime.ConversationNotFound as exc:
        raise HTTPException(status_code=404, detail="会话不存在") from exc
    except SQLAlchemyError as exc:
        logger.warning("数据库错误（%s）", type(exc).__name__)
        raise HTTPException(status_code=503, detail="数据库暂时不可用，请稍后重试") from exc
    except Exception as exc:
        logger.warning("上游对话失败（%s）", type(exc).__name__)
        raise HTTPException(status_code=502, detail="上游模型暂时不可用，请稍后重试") from exc

    state = result["state"]
    return AgentResponse.model_validate({
        "conversation_id": result["conversation_id"],
        "answer": state["answer"],
        "tool_calls": state["tool_calls"],
        "tool_results": state["tool_results"],
        "suggested_actions": state["suggested_actions"],
        "interrupt": result.get("interrupt"),
    })
