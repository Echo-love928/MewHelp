from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
    )

    chat_model: str = Field(min_length=1)
    chat_base_url: str = Field(min_length=1)
    chat_api_key: SecretStr = Field(min_length=1)
    intent_model: str = ""
    intent_small_model: str = ""
    intent_mode: Literal["accuracy", "cost"] = "accuracy"
    intent_conf_threshold: float = Field(default=0.75, ge=0, le=1)
    token_budget: int = Field(default=2000, gt=0)
    max_agent_steps: int = Field(default=6, gt=0)
    checkpointer_db_path: str = Field(default="data/ch05_checkpoints.sqlite", min_length=1)
    database_url: str = "mysql+asyncmy://root:root@localhost:3306/mewhelp"
    test_database_url: str = "mysql+asyncmy://root:root@localhost:3306/mewhelp_test"
    embed_base_url: str = "https://api.siliconflow.cn/v1"
    embed_api_key: SecretStr | None = None
    siliconflow_api_key: SecretStr | None = None
    embed_model: str = "BAAI/bge-m3"
    rerank_base_url: str = "https://api.siliconflow.cn/v1"
    rerank_api_key: SecretStr | None = None
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_min_score: float = Field(default=0.3, ge=0, le=1)
    rag_chat_base_url: str = "https://api.siliconflow.cn/v1"
    rag_chat_api_key: SecretStr | None = None
    rag_chat_model: str = "zai-org/GLM-5.2"
    milvus_uri: str = Field(default="http://localhost:19530", validation_alias="KB_MILVUS_URI")
    milvus_collection: str = Field(default="knowledge", validation_alias="KB_MILVUS_COLLECTION")
    retrieval_candidates: int = Field(default=50, ge=10, le=1000)
    retrieval_top_k: int = Field(default=10, ge=1, le=30)
    retrieval_min_score: float = Field(default=0.4, ge=-1, le=1)


settings = Settings()
