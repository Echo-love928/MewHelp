import asyncio

from app.kb import sources
from app.kb.dualwrite import write_pending


async def main() -> None:
    for name in sources.SOURCE_TYPES:
        result = await write_pending(sources.load_source(name), sources.PREVIOUS_SECTIONS.get(name))
        print(f"{name} · 入库 {result['inserted']} 块，更新 {result.get('refreshed', 0)} 块，跳过 {result['skipped']} 块")


if __name__ == "__main__":
    asyncio.run(main())
