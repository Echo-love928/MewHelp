#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export PYTHONUTF8=1
exec uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 8000
