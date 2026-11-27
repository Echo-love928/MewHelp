import argparse
import asyncio

from app.kb.mining import mine_knowledge


async def main(batch_size: int) -> None:
    counts = await mine_knowledge(batch_size)
    print(f"本次抽出 {counts['extracted']} 对，保留 {counts['kept']} 对，丢弃 {counts['discarded']} 对")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="从历史会话抽取可复用问答")
    parser.add_argument("--batch-size", type=int, default=20)
    asyncio.run(main(parser.parse_args().batch_size))
