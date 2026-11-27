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
    token_budget: int = Field(default=2000, gt=0)
    database_url: str = "mysql+asyncmy://root:root@localhost:3306/mewhelp"
    test_database_url: str = "mysql+asyncmy://root:root@localhost:3306/mewhelp_test"
    embed_base_url: str = "https://api.siliconflow.cn/v1"
    embed_api_key: SecretStr | None = None
    siliconflow_api_key: SecretStr | None = None
    embed_model: str = "BAAI/bge-m3"
    milvus_uri: str = Field(default="data/milvus_knowledge.db", validation_alias="KB_MILVUS_URI")
    retrieval_top_k: int = Field(default=3, ge=1, le=30)
    retrieval_min_score: float = Field(default=0.4, ge=-1, le=1)


settings = Settings()
