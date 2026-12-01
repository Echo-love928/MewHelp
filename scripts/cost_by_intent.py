import argparse
import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone

from filelock import FileLock

from app.core.flywheel_reports import COST_NAME, REPORT_DIR, write_report
from app.core.observability import get_langfuse

ROW_LIMIT = 1000


def query_window(client, start: datetime, end: datetime) -> list[dict]:
    query = {
        "view": "observations",
        "dimensions": [{"field": "traceId"}, {"field": "tags"}],
        "metrics": [{"measure": "totalTokens", "aggregation": "sum"}],
        "fromTimestamp": start.isoformat(),
        "toTimestamp": end.isoformat(),
        "config": {"row_limit": ROW_LIMIT},
    }
    rows = client.api.metrics.metrics(query=json.dumps(query)).data
    if len(rows) < ROW_LIMIT:
        return rows
    if (end - start).total_seconds() <= 1:
        raise RuntimeError("单秒内的 Langfuse 统计仍超过行数上限")
    middle = start + (end - start) / 2
    return query_window(client, start, middle) + query_window(client, middle, end)


def aggregate(rows: list[dict]) -> list[dict]:
    trace_tokens = defaultdict(int)
    trace_intents: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        trace_id = row.get("traceId")
        if not trace_id:
            continue
        trace_tokens[trace_id] += int(row.get("sum_totalTokens") or 0)
        tags = row.get("tags") or []
        for tag in [tags] if isinstance(tags, str) else tags:
            if tag.startswith("intent:"):
                trace_intents[trace_id].add(tag.removeprefix("intent:"))
    totals = defaultdict(lambda: {"count": 0, "tokens": 0})
    for trace_id, intents in trace_intents.items():
        intent = next(iter(intents)) if len(intents) == 1 else "意图冲突"
        totals[intent]["count"] += 1
        totals[intent]["tokens"] += trace_tokens[trace_id]
    total_tokens = sum(row["tokens"] for row in totals.values())
    return sorted(
        ({"intent": intent, **row, "average_tokens": round(row["tokens"] / row["count"], 1),
          "share": row["tokens"] / total_tokens if total_tokens else 0}
         for intent, row in totals.items()),
        key=lambda row: (-row["tokens"], row["intent"]),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="按 Langfuse trace 的意图统计 token")
    parser.add_argument("--days", type=int, default=7)
    args = parser.parse_args()
    if args.days < 1:
        parser.error("--days 须大于 0")
    client = get_langfuse()
    if client is None:
        print("请先配置 Langfuse 并积累对话 trace")
        return 1
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=args.days)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with FileLock(REPORT_DIR / ".cost-report.lock", timeout=0):
        rows = aggregate(query_window(client, start, end))
        lines = [f"=== 按意图统计 token · 最近 {args.days} 天 ===", "意图 | 请求数 | 总 token | 平均 token | 占比"]
        lines += [f"{row['intent']} | {row['count']} | {row['tokens']:,} | {row['average_tokens']:,.1f} | {row['share']:.1%}"
                  for row in rows]
        if not rows:
            lines.append("时间窗内没有带意图标签的 trace，请先发起几轮对话。")
        write_report(COST_NAME, {"days": args.days, "from": start.isoformat(), "to": end.isoformat(), "rows": rows}, lines)
        print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
