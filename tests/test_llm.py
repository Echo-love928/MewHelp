from app.config import settings
from app.core.llm import get_chat_model


def test_factory_uses_configured_upstream():
    model = get_chat_model()
    assert model.model_name == settings.chat_model
    assert model.openai_api_base == settings.chat_base_url
    assert model.openai_api_key == settings.chat_api_key
    assert model.streaming is False


def test_factory_supports_streaming():
    assert get_chat_model(streaming=True).streaming is True
