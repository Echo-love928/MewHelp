import re
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncConnection

_STATEMENT_END = re.compile(r";[ \t]*$", re.MULTILINE)


async def apply_sql_file(connection: AsyncConnection, path: Path) -> None:
    # Repository scripts place statement terminators at line ends.
    sql = "\n".join(
        line for line in path.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("--")
    )
    for statement in _STATEMENT_END.split(sql):
        if statement.strip():
            await connection.exec_driver_sql(statement)
