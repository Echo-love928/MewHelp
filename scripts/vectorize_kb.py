import argparse
import asyncio

from app.kb.dualwrite import vectorize_pending


async def main(batch_size: int) -> None:
    count = await vectorize_pending(batch_size)
    print(f"本次补齐 {count} 块向量")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="补齐 MySQL 中 pending 的知识向量")
    parser.add_argument("--batch-size", type=int, default=16)
    asyncio.run(main(parser.parse_args().batch_size))
