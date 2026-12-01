import argparse
import asyncio
import logging

from filelock import Timeout

from app.core.flywheel import process_pending


def main() -> int:
    parser = argparse.ArgumentParser(description="批量归并低置信度问题")
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit 须大于 0")
    logging.basicConfig(level=logging.WARNING)
    try:
        stats = asyncio.run(process_pending(args.limit))
    except Timeout:
        print("已有飞轮批处理正在运行")
        return 1
    print(f"处理 {stats.processed} 条，新建 {stats.created} 条，归并 {stats.merged} 条，待重试 {stats.skipped} 条")
    return int(stats.skipped > 0)


if __name__ == "__main__":
    raise SystemExit(main())
