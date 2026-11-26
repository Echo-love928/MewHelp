#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

exec uv run --locked python -X utf8 scripts/demo_chat.py "$@"
