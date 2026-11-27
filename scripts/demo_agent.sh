#!/usr/bin/env bash
set -euo pipefail

base_url="${1:-http://127.0.0.1:8000}"
for question in '订单 1001 的物流到哪了' '退货政策是什么' '邮费是多少'; do
  printf '\n%s\n' "$question"
  printf '{"user_id":"demo-agent","message":"%s"}' "$question" \
    | curl -fsS --noproxy 'localhost,127.0.0.1' "${base_url%/}/api/agent" \
      -H 'Content-Type: application/json' --data-binary @- \
    | uv run --locked python -X utf8 -m json.tool --no-ensure-ascii
done
