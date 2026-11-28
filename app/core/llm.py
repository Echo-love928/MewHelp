from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from app.config import settings


def get_chat_model(
    streaming: bool = False, temperature: float = 0.3, *, rag: bool = False, model: str | None = None,
    summary: bool = False, max_tokens: int | None = None,
) -> ChatOpenAI:
    siliconflow_rag = rag and settings.rag_chat_base_url.rstrip("/") == "https://api.siliconflow.cn/v1"
    key = settings.chat_api_key
    base_url = settings.chat_base_url
    model_name = settings.chat_model
    if rag:
        base_url = settings.rag_chat_base_url
        model_name = settings.rag_chat_model
        key = settings.rag_chat_api_key
        if not key and siliconflow_rag:
            key = settings.siliconflow_api_key or settings.embed_api_key
        if not key and settings.rag_chat_base_url.rstrip("/") == settings.chat_base_url.rstrip("/"):
            key = settings.chat_api_key
        if not key:
            raise RuntimeError("请配置 RAG_CHAT_API_KEY")
    elif summary:
        key = settings.summary_api_key or key
        base_url = settings.summary_base_url or base_url
        model_name = settings.summary_model or model_name
    return ChatOpenAI(
        model=model or model_name,
        base_url=base_url,
        api_key=key,
        max_tokens=max_tokens,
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
