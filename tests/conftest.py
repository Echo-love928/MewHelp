import os

# Supply isolated settings before importing the app in test modules.
os.environ.update(
    CHAT_BASE_URL="https://model.example/v1",
    CHAT_MODEL="offline-test-model",
    CHAT_API_KEY="offline-test-key",
    TOKEN_BUDGET="2000",
    LANGSMITH_TRACING="false",
    LANGCHAIN_TRACING_V2="false",
)
