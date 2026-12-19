"""A read-only SQLite MCP server: the analyst's database tools behind the Model Context Protocol.

    python -m baseagent.mcp_servers.sqlite --db path/to/file.sqlite [--schema-dir DIR] [--name NAME]

It serves one database over stdio. The server process owns the connection (``mode=ro``,
``query_only``, the authorizer that refuses ATTACH, writes and most PRAGMAs, the per-query
deadline): the agent's process never opens the file. Tools:

* ``tables()``: the table names.
* ``describe_table(table)``: columns, descriptions, keys and sample rows.
* ``query(sql)``: one read-only statement; the first ``VIEW_ROWS`` rows, the count, any error.
* ``profile_column(table, column)``: counts, top values, formats and spellings of one column.
* ``columns()``: every table's column names.

Every tool answers with one JSON object (``{"error": ...}`` for a problem the model should
see), so the client can rebuild exactly what the direct tools produce: the MCP round is a
refactor check, and the agent must see the same text either way. The harness's policy (the
refusal rules of ``submit_sql``, the column check, the agent's state) stays with the client.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from baseagent.agents.analyst.sql import Database, profile, run_query
from baseagent.agents.analyst.sql_mcp import encode_result
from baseagent.core.tools import ToolError

SERVER_NAME = "baseagent-sqlite"


def build_server(database: Database) -> MCPServer:
    """The server for one database. Tool errors the model should read come back as
    ``{"error": message}``, the same message the direct tools raise."""
    server = MCPServer(SERVER_NAME, instructions=f"Read-only SQLite database {database.name}.",
                       log_level="WARNING")  # stderr stays quiet in runs

    def answer(fn) -> str:
        try:
            return json.dumps(fn(), ensure_ascii=False)
        except ToolError as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)

    @server.tool(structured_output=False)
    def tables() -> str:
        """The database's table names."""
        return answer(lambda: {"name": database.name, "tables": database.tables()})

    @server.tool(structured_output=False)
    def describe_table(table: str) -> str:
        """A table's columns (type, description), foreign keys and a few sample rows."""
        return answer(lambda: {"table": database.resolve(table), "text": database.describe(table)})

    @server.tool(structured_output=False)
    def query(sql: str) -> str:
        """Run one read-only SQLite statement: the first rows, the row count, or the error."""
        return answer(lambda: encode_result(run_query(database.path, sql)))

    @server.tool(structured_output=False)
    def profile_column(table: str, column: str) -> str:
        """Counts, top values, types, text formats and near-duplicate spellings of one column."""
        def run():
            name, real = database.resolve_column(table, column)
            return {"column": f"{name}.{real}", "text": profile(database.path, name, real)}
        return answer(run)

    @server.tool(structured_output=False)
    def columns() -> str:
        """Every table's column names."""
        return answer(database.columns)

    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--db", type=Path, required=True, help="the .sqlite file (opened read-only)")
    parser.add_argument("--schema-dir", type=Path, help="one JSON schema doc per table (Spider 2.0-Lite)")
    parser.add_argument("--name", help="the database's name (default: the file's stem)")
    args = parser.parse_args(argv)
    if not args.db.is_file():
        parser.error(f"no such file: {args.db}")
    database = Database(name=args.name or args.db.stem, path=args.db, schema_dir=args.schema_dir)
    build_server(database).run("stdio")


if __name__ == "__main__":
    main()
