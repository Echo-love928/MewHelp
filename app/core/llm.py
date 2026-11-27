from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from app.config import settings


def get_chat_model(
    streaming: bool = False, temperature: float = 0.3, *, rag: bool = False, model: str | None = None,
) -> ChatOpenAI:
    siliconflow_rag = rag and settings.rag_chat_base_url.rstrip("/") == "https://api.siliconflow.cn/v1"
    key = settings.chat_api_key
    if rag:
        key = settings.rag_chat_api_key
        if not key and siliconflow_rag:
            key = settings.siliconflow_api_key or settings.embed_api_key
        if not key and settings.rag_chat_base_url.rstrip("/") == settings.chat_base_url.rstrip("/"):
            key = settings.chat_api_key
        if not key:
            raise RuntimeError("请配置 RAG_CHAT_API_KEY")
    return ChatOpenAI(
        model=model or (settings.rag_chat_model if rag else settings.chat_model),
        base_url=settings.rag_chat_base_url if rag else settings.chat_base_url,
        api_key=key,
        streaming=streaming,
        stream_usage=streaming,
        use_responses_api=False,
        timeout=60,
        max_retries=1 if rag else 0,
        temperature=temperature,
        extra_body={"enable_thinking": False} if siliconflow_rag else None,
    )


async def structured[T: BaseModel](schema: type[T], system: str, text: str, temperature: float = 0.3) -> T:
    model = get_chat_model(temperature=temperature, rag=True)
    result = await model.with_structured_output(schema, method="function_calling").ainvoke([
        SystemMessage(system), HumanMessage(text),
    ])
    if result is None:
        raise ValueError("结构化模型返回空结果")
    return result
