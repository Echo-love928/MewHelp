import asyncio
import sys

from app.db.base import engine
from app.db.schema import apply_sql_file
from app.kb.dualwrite import mutation_lock
from app.kb.sources import ROOT_DIR

_SQL = {"schema": "ch03-ddl.sql", "seed": "ch03-seed.sql", "rag": "ch04-ddl.sql"}


async def main(action: str) -> None:
    filename = _SQL[action]
    async with mutation_lock(), engine.begin() as connection:
        await apply_sql_file(connection, ROOT_DIR / "sql" / filename)
    print(f"已应用 {filename}")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
