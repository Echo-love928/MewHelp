import re
from pathlib import Path

from sqlalchemy import inspect
from sqlalchemy.ext.asyncio import AsyncConnection

from app.db.models import TopicClassification

_STATEMENT_END = re.compile(r";[ \t]*$", re.MULTILINE)
CH09_DDL = Path(__file__).resolve().parents[2] / "sql" / "ch09-ddl.sql"
CH10_DDL = CH09_DDL.with_name("ch10-ddl.sql")


def sql_statements(path: Path) -> list[str]:
    # Repository scripts place statement terminators at line ends.
    sql = "\n".join(
        line for line in path.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("--")
    )
    return [statement.strip() for statement in _STATEMENT_END.split(sql) if statement.strip()]


async def apply_sql_file(connection: AsyncConnection, path: Path) -> None:
    for statement in sql_statements(path):
        await connection.exec_driver_sql(statement)


async def apply_flywheel_schema(connection: AsyncConnection) -> None:
    # Keep the supplied DDL for fresh installs. Existing volumes can rerun this upgrade.
    def schema_state(conn):
        inspector = inspect(conn)
        columns = {column["name"] for column in inspector.get_columns("low_confidence_questions")}
        return set(inspector.get_table_names()), columns

    tables, columns = await connection.run_sync(schema_state)
    for statement in sql_statements(CH09_DDL):
        if statement.startswith("CREATE TABLE ") and statement.split()[2] in tables:
            continue
        if statement.startswith("ALTER TABLE ") and {"retrieved_chunks", "matched_review_id"} <= columns:
            continue
        await connection.exec_driver_sql(statement)


async def apply_topic_schema(connection: AsyncConnection) -> None:
    if connection.dialect.name == "sqlite":
        await connection.run_sync(TopicClassification.__table__.create, checkfirst=True)
    elif not await connection.run_sync(lambda conn: inspect(conn).has_table("topic_classifications")):
        await apply_sql_file(connection, CH10_DDL)
