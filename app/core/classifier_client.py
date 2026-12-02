"""Client for the loopback-only classifier process."""

from typing import Annotated

import httpx
from pydantic import BaseModel, Field, StringConstraints, model_validator

from app.core.taxonomy import TOPIC_CLASSES
from app.core.topic_artifacts import CLASSIFIER_URL

QuestionText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=6000)]
BatchScore = Annotated[float, Field(ge=0, le=1)]


class Classification(BaseModel):
    labels: list[str]
    scores: dict[str, BatchScore]
    fallback: bool = False

    @model_validator(mode="after")
    def validate_topics(self):
        if (set(self.scores) != set(TOPIC_CLASSES) or not self.labels
                or len(set(self.labels)) != len(self.labels)
                or not set(self.labels) <= set(self.scores)):
            raise ValueError("分类器返回了不完整或未知的类目")
        return self


class ClassifierResponse(BaseModel):
    results: list[Classification]
    threshold: BatchScore
    model_id: str


def client(timeout: float = 30) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=CLASSIFIER_URL, timeout=timeout, trust_env=False)


async def classify(connection: httpx.AsyncClient, texts: list[str]) -> ClassifierResponse:
    response = await connection.post("/classify", json={"texts": texts})
    response.raise_for_status()
    result = ClassifierResponse.model_validate(response.json())
    if len(result.results) != len(texts):
        raise ValueError("分类器返回的条数与请求不符")
    return result


async def service_status() -> dict:
    try:
        async with client(timeout=1.5) as connection:
            response = await connection.get("/healthz")
            response.raise_for_status()
            payload = response.json()
            if payload.get("status") != "ok" or not payload.get("model_id"):
                raise ValueError("探活响应无效")
            return {**payload, "online": True}
    except (httpx.HTTPError, ValueError, AttributeError):
        return {"online": False}
