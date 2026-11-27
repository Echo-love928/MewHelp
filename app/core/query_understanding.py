import asyncio
import logging
import re

from pydantic import BaseModel, Field

from app.core.llm import structured
from app.core.prompts import QUERY_REWRITE_SYSTEM

logger = logging.getLogger(__name__)
_MODELS = re.compile(r"\b[A-Z]{1,8}-[A-Z0-9]*\d[A-Z0-9-]*\b", re.IGNORECASE)
_SYNONYMS = (
    ("邮费", "运费"), ("包邮", "免运费"), ("退钱", "退款"),
    ("修理", "维修"), ("补差价", "价保"), ("到账", "原路退回"),
)


class QueryRewrite(BaseModel):
    standard: str = Field(description="标准问法，保留型号和关键条件")
    expanded: list[str] = Field(description="与原问题有关的同义词或俗称")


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
