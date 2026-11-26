import pytest
from pydantic import ValidationError

from app.config import Settings


def test_model_configuration_is_required(monkeypatch):
    for name in ("CHAT_BASE_URL", "CHAT_MODEL", "CHAT_API_KEY"):
        monkeypatch.delenv(name)

    with pytest.raises(ValidationError) as error:
        Settings(_env_file=None)

    assert {item["loc"][0] for item in error.value.errors()} == {
        "chat_base_url",
        "chat_model",
        "chat_api_key",
    }


def test_token_budget_defaults_to_2000_and_can_be_overridden(monkeypatch):
    monkeypatch.delenv("TOKEN_BUDGET")
    assert Settings(_env_file=None).token_budget == 2000
    monkeypatch.setenv("TOKEN_BUDGET", "500")
    assert Settings(_env_file=None).token_budget == 500


def test_settings_can_be_loaded_from_dotenv(monkeypatch, tmp_path):
    for name in ("CHAT_BASE_URL", "CHAT_MODEL", "CHAT_API_KEY", "TOKEN_BUDGET"):
        monkeypatch.delenv(name)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "CHAT_BASE_URL=https://local.example/v1\n"
        "CHAT_MODEL=another-model\nCHAT_API_KEY=fake-key\nTOKEN_BUDGET=300\n",
        encoding="utf-8",
    )

    config = Settings(_env_file=env_file)

    assert config.chat_base_url == "https://local.example/v1"
    assert config.chat_model == "another-model"
    assert config.chat_api_key.get_secret_value() == "fake-key"
    assert config.token_budget == 300
