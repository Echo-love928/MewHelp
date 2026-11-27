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


settings = Settings()
