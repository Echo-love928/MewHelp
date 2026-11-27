import asyncio
import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, field_validator

from app.core.llm import get_chat_model, structured
from app.core.prompts import EXPAND_QUERIES_SYSTEM, QUERY_REWRITE_SYSTEM

logger = logging.getLogger(__name__)
_MODELS = re.compile(r"\b[A-Z]{1,8}-[A-Z0-9]*\d[A-Z0-9-]*\b", re.IGNORECASE)
_SYNONYMS = (
    ("邮费", "运费"), ("包邮", "免运费"), ("退钱", "退款"),
    ("修理", "维修"), ("补差价", "价保"), ("到账", "原路退回"),
)


class QueryRewrite(BaseModel):
    standard: str = Field(description="标准问法，保留型号和关键条件")
    expanded: list[str] = Field(description="与原问题有关的同义词或俗称")


class QueryExpansion(BaseModel, extra="forbid"):
    queries: list[str] = Field(min_length=3, max_length=3)

    @field_validator("queries")
    @classmethod
    def validate_queries(cls, queries: list[str]) -> list[str]:
        cleaned = [query.strip() for query in queries]
        if not all(0 < len(query) <= 512 for query in cleaned) or len(set(cleaned)) != 3:
            raise ValueError("扩写需要三条不同的非空短查询")
        return cleaned


async def expand_queries(query: str) -> list[str]:
    try:
        model = get_chat_model(temperature=0).with_structured_output(QueryExpansion, method="json_mode")
        result = await model.ainvoke([SystemMessage(EXPAND_QUERIES_SYSTEM), HumanMessage(query)])
        if result is None:
            raise ValueError("扩写模型返回空结果")
        return result.queries
    except Exception as exc:
        logger.warning("政策扩写失败，使用原查询检索（%s）", type(exc).__name__)
        return [query]


async def understand(query: str) -> QueryRewrite:
    expansions = [word for group in _SYNONYMS if any(word in query for word in group) for word in group]
    try:
        result = await asyncio.wait_for(structured(QueryRewrite, QUERY_REWRITE_SYSTEM, query), timeout=12)
        standard = result.standard.strip() or query
        # A rewrite cannot drop an original model ID or introduce a new one.
        if set(_MODELS.findall(query.upper())) != set(_MODELS.findall(standard.upper())):
            standard = query
        expansions.extend(word.strip() for word in result.expanded[:6] if 0 < len(word.strip()) <= 40)
        return QueryRewrite(standard=standard[:512], expanded=list(dict.fromkeys(expansions)))
    except Exception as exc:
        logger.info("查询改写回退至原句（%s）", type(exc).__name__)
        return QueryRewrite(standard=query, expanded=list(dict.fromkeys(expansions)))
