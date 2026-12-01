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
    model_context_window: int = Field(default=0, ge=0)
    context_budget_turns: int = Field(default=20, gt=0)
    max_user_input_tokens: int = Field(default=2000, gt=0)
    max_output_tokens: int = Field(default=10000, gt=0)
    system_prompt_tokens: int = Field(default=700, ge=0)
    evidence_tokens_per_chunk: int = Field(default=160, gt=0)
    layer1_ratio: float = Field(default=0.7, gt=0, lt=1)
    layer2_reply_keep_chars: int = Field(default=60, gt=0)
    layer2_tool_keep_tokens: int = Field(default=200, ge=0)
    tool_result_max_tokens: int = Field(default=3000, gt=0)
    agent_step_ai_tokens: int = Field(default=500, ge=0)
    summary_inject_segments: int = Field(default=3, gt=0)
    summary_tokens_per_segment: int = Field(default=250, gt=0)
    budget_safety_margin: int = Field(default=1000, ge=0)
    zh_chars_per_token: float = Field(default=1.2, gt=0)
    context_window_max_tokens: int = Field(default=0, ge=0)
    summary_model: str = ""
    summary_base_url: str = ""
    summary_api_key: SecretStr | None = None
    mcp_logistics_url: str = "http://127.0.0.1:8101/mcp"
    mcp_aftersales_url: str = "http://127.0.0.1:8102/mcp"
    tool_default_timeout: float = Field(default=5.0, gt=0)
    mcp_tool_timeout: float = Field(default=10.0, gt=0)
    tool_max_retries: int = Field(default=2, ge=0, le=255)
    demo_ticket_delay_seconds: float = Field(default=0.0, ge=0)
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
    # 第 4 章 A/B/C/D 桶 240 题实时校准，Youden J = 0.8611。
    evidence_confidence_threshold: float = Field(default=0.17, ge=0, le=1)
    rag_chat_base_url: str = "https://api.siliconflow.cn/v1"
    rag_chat_api_key: SecretStr | None = None
    rag_chat_model: str = "zai-org/GLM-5.2"
    milvus_uri: str = Field(default="http://localhost:19530", validation_alias="KB_MILVUS_URI")
    milvus_collection: str = Field(default="knowledge", validation_alias="KB_MILVUS_COLLECTION")
    retrieval_candidates: int = Field(default=50, ge=10, le=1000)
    retrieval_top_k: int = Field(default=10, ge=1, le=30)
    retrieval_min_score: float = Field(default=0.4, ge=-1, le=1)
    langfuse_public_key: str = ""
    langfuse_secret_key: SecretStr = SecretStr("")
    langfuse_base_url: str = ""


settings = Settings()
