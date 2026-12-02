import json
import os
import socket
import subprocess
import sys
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio

# Supply isolated settings before importing the app in test modules.
os.environ.update(
    CHAT_BASE_URL="https://model.example/v1",
    CHAT_MODEL="offline-test-model",
    CHAT_API_KEY="offline-test-key",
    MODEL_CONTEXT_WINDOW="128000",
    TOKEN_BUDGET="2000",
    LANGSMITH_TRACING="false",
    LANGCHAIN_TRACING_V2="false",
    LANGFUSE_PUBLIC_KEY="",
    LANGFUSE_SECRET_KEY="",
    LANGFUSE_BASE_URL="",
)


@pytest.fixture
def start_mcp(tmp_path):
    from contextlib import ExitStack

    with ExitStack() as stack:
        def start(module, *, port=None, delay=0):
            if port is None:
                with socket.socket() as address:
                    address.bind(("127.0.0.1", 0))
                    port = address.getsockname()[1]
            log_path = tmp_path / f"{module.rsplit('.', 1)[-1]}-{port}.log"
            log = stack.enter_context(log_path.open("wb"))
            process = subprocess.Popen(
                [sys.executable, "-X", "utf8", "-m", module],
                env={**os.environ, "PORT": str(port), "MOCK_DELAY_SECONDS": str(delay)},
                stdout=log, stderr=subprocess.STDOUT,
            )

            def stop():
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=5)

            stack.callback(stop)
            deadline = time.monotonic() + 15
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                        return f"http://127.0.0.1:{port}/mcp", port, stop
                except OSError:
                    time.sleep(0.05)
            raise RuntimeError(f"MCP 启动失败：{log_path.read_text(encoding='utf-8')}")

        yield start


@pytest.fixture
def mcp_urls(start_mcp, monkeypatch):
    from app.config import settings

    logistics, _, _ = start_mcp("mcp_servers.logistics_server")
    aftersales, _, _ = start_mcp("mcp_servers.aftersales_server")
    monkeypatch.setattr(settings, "mcp_logistics_url", logistics)
    monkeypatch.setattr(settings, "mcp_aftersales_url", aftersales)
    return logistics, aftersales


@pytest.fixture
def fake_repository(monkeypatch):
    from app.db import repository

    conversations = {}
    messages = {}

    async def create_conversation(user_id):
        cid = len(conversations) + 1
        conversations[cid] = SimpleNamespace(
            user_id=user_id, summary=None, summary_upto_msg_id=None, layer1_from_msg_id=None,
        )
        messages[cid] = []
        return cid

    async def get_conversation(cid):
        return conversations.get(cid)

    async def append_message(cid, role, content=None, tool_calls=None, tool_call_id=None):
        msg_id = sum(map(len, messages.values())) + 1
        messages[cid].append(SimpleNamespace(
            id=msg_id, role=role, content=content, tool_calls=tool_calls, tool_call_id=tool_call_id,
        ))
        return msg_id

    async def list_messages(cid):
        return list(messages[cid])

    async def update_layer1_from(cid, msg_id):
        conversations[cid].layer1_from_msg_id = msg_id

    async def insert_tool_audit(**kwargs):
        pass

    monkeypatch.setattr(repository, "create_conversation", create_conversation)
    monkeypatch.setattr(repository, "get_conversation", get_conversation)
    monkeypatch.setattr(repository, "append_message", append_message)
    monkeypatch.setattr(repository, "list_messages", list_messages)
    monkeypatch.setattr(repository, "update_layer1_from", update_layer1_from)
    monkeypatch.setattr(repository, "insert_tool_audit", insert_tool_audit)
    return messages


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def test_engine():
    from sqlalchemy import inspect
    from sqlalchemy.engine import make_url
    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlalchemy.pool import NullPool

    from app.config import settings
    from app.db.schema import apply_flywheel_schema, apply_sql_file, apply_topic_schema

    url = make_url(settings.test_database_url)
    if url.database != "mewhelp_test":
        raise ValueError("TEST_DATABASE_URL 必须指向 mewhelp_test")
    admin = create_async_engine(url.set(database=""), isolation_level="AUTOCOMMIT")
    try:
        async with admin.connect() as connection:
            await connection.exec_driver_sql("CREATE DATABASE IF NOT EXISTS mewhelp_test CHARACTER SET utf8mb4")
    finally:
        await admin.dispose()

    engine = create_async_engine(url, poolclass=NullPool, json_serializer=partial(json.dumps, ensure_ascii=False))
    try:
        sql_dir = Path(__file__).resolve().parents[1] / "sql"
        async with engine.begin() as connection:
            for filename in ("ch02-ddl.sql", "ch03-ddl.sql", "ch04-ddl.sql", "ch06-ticket-type.sql"):
                await apply_sql_file(connection, sql_dir / filename)
            columns = await connection.run_sync(
                lambda conn: {column["name"] for column in inspect(conn).get_columns("conversations")}
            )
            if "summary_upto_msg_id" not in columns:
                await apply_sql_file(connection, sql_dir / "ch07-ddl.sql")
            if "layer1_from_msg_id" not in columns:
                await apply_sql_file(connection, sql_dir / "ch07-layers.sql")
            await apply_sql_file(connection, sql_dir / "ch08-ddl.sql")
            await apply_flywheel_schema(connection)
            await apply_topic_schema(connection)
        yield engine
    finally:
        await engine.dispose()


@pytest_asyncio.fixture
async def db_session_factory(test_engine, monkeypatch):
    from sqlalchemy.ext.asyncio import async_sessionmaker

    from app.db import base

    async with test_engine.connect() as connection, connection.begin() as transaction:
        factory = async_sessionmaker(
            connection, expire_on_commit=False, join_transaction_mode="create_savepoint"
        )
        monkeypatch.setattr(base, "async_session", factory)
        try:
            yield factory
        finally:
            await transaction.rollback()
