from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints


class ChatRequest(BaseModel):
    user_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    conversation_id: int | None = Field(default=None, strict=True, gt=0, le=2**63 - 1)
