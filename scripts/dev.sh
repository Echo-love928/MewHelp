#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export PYTHONUTF8=1
uv run --locked python -X utf8 -m scripts.mcp_services up
exec uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 8000
