import asyncio
import sys

from app.db.base import engine
from app.db.schema import apply_flywheel_schema, apply_sql_file, apply_topic_schema
from app.kb.dualwrite import mutation_lock
from app.kb.sources import ROOT_DIR

_SQL = {"schema": "ch03-ddl.sql", "seed": "ch03-seed.sql", "rag": "ch04-ddl.sql",
        "flywheel": "ch09-ddl.sql", "topics": "ch10-ddl.sql"}


async def main(action: str) -> None:
    filename = _SQL[action]
    async with mutation_lock(), engine.begin() as connection:
        if action == "flywheel":
            await apply_flywheel_schema(connection)
        elif action == "topics":
            await apply_topic_schema(connection)
        else:
            await apply_sql_file(connection, ROOT_DIR / "sql" / filename)
    print(f"已应用 {filename}")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
