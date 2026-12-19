"""The analyst's database through the SQLite MCP server (``baseagent.mcp_servers.sqlite``).

``McpDatabase`` has the methods the "sql" tools call on a ``Database`` (``describe_table``,
``query``, ``profile_column``, ``all_columns``, ``tables``), and answers them by calling the
server's tools over stdio. The server runs as a child process per database and owns the
read-only connection; the agent's process never opens the file.

    db = McpDatabase(Database("shop", path))
    await db.connect()          # starts the server, reads the table list
    agent.use_database(db)
    ...
    await db.close()            # in the same task as connect (AnalystAgent.close does it)

The answers are rebuilt into the same values the direct tools use, so the agent sees the
same text either way: the MCP round checks the refactor, the score should not move.
"""

from __future__ import annotations

import base64
import json
import sys
from contextlib import AsyncExitStack
from dataclasses import asdict
from pathlib import Path
from typing import Any

from baseagent.agents.analyst.sql import QUERY_SECONDS, Database, QueryResult
from baseagent.core.tools import ToolError

SERVER_MODULE = "baseagent.mcp_servers.sqlite"
CALL_SECONDS = QUERY_SECONDS + 15  # the server stops a query at QUERY_SECONDS itself


# ---------------------------------------------------------------- results as JSON (both sides)

def encode_value(value: Any) -> Any:
    """A cell as JSON: bytes become ``{"$bytes": base64}``; floats keep their exact repr."""
    if isinstance(value, bytes):
        return {"$bytes": base64.b64encode(value).decode("ascii")}
    return value


def decode_value(value: Any) -> Any:
    if isinstance(value, dict) and set(value) == {"$bytes"}:
        return base64.b64decode(value["$bytes"])
    return value


def encode_result(result: QueryResult) -> dict:
    data = asdict(result)
    data["rows"] = [[encode_value(v) for v in row] for row in result.rows]
    return data


def decode_result(data: dict) -> QueryResult:
    return QueryResult(columns=list(data["columns"]),
                       rows=[tuple(decode_value(v) for v in row) for row in data["rows"]],
                       total=data["total"], more=data["more"], error=data["error"],
                       timed_out=data["timed_out"])


class McpDatabase:
    def __init__(self, database: Database, python: str | None = None):
        self.name = database.name
        self.path: Path = database.path
        self.schema_dir = database.schema_dir
        self.python = python or sys.executable
        self._stack: AsyncExitStack | None = None
        self._session = None
        self._tables: list[str] = []

    def server_args(self) -> list[str]:
        args = ["-m", SERVER_MODULE, "--db", str(self.path), "--name", self.name]
        if self.schema_dir:
            args += ["--schema-dir", str(self.schema_dir)]
        return args

    async def connect(self) -> McpDatabase:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        stack = AsyncExitStack()
        try:
            params = StdioServerParameters(command=self.python, args=self.server_args())
            # The server's stderr goes to the process's real stderr: a captured sys.stderr (as
            # under pytest) has no file descriptor to hand to a child process.
            read, write = await stack.enter_async_context(stdio_client(params, errlog=sys.__stderr__))
            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            self._stack, self._session = stack, session
            self._tables = (await self._call("tables"))["tables"]
        except BaseException:
            await stack.aclose()
            self._stack = self._session = None
            raise
        return self

    async def close(self) -> None:
        stack, self._stack, self._session = self._stack, None, None
        if stack is not None:
            await stack.aclose()

    @property
    def connected(self) -> bool:
        return self._session is not None

    async def _call(self, tool: str, **arguments) -> dict:
        if self._session is None:
            raise ToolError("The database server is not connected.")
        result = await self._session.call_tool(tool, arguments, read_timeout_seconds=CALL_SECONDS)
        text = "".join(getattr(block, "text", "") for block in result.content)
        if result.is_error:
            raise ToolError(f"The database server failed: {text}")
        data = json.loads(text)
        if isinstance(data, dict) and set(data) == {"error"}:
            raise ToolError(data["error"])  # the same message the direct tool raises
        return data

    # ------------------------------------------------------------ what the tools call

    def tables(self) -> list[str]:
        return list(self._tables)

    async def describe_table(self, table: str) -> tuple[str, str]:
        data = await self._call("describe_table", table=table)
        return data["table"], data["text"]

    async def query(self, sql: str) -> QueryResult:
        return decode_result(await self._call("query", sql=sql))

    async def profile_column(self, table: str, column: str) -> tuple[str, str]:
        data = await self._call("profile_column", table=table, column=column)
        return data["column"], data["text"]

    async def all_columns(self) -> dict[str, list[str]]:
        return await self._call("columns")
