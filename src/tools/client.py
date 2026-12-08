"""Connect an agent to the shop MCP server and call its tools.

Both systems go through this, so tool calls are recorded the same way for the eval.

    async with connect_shop(db_path) as shop:            # spawns `python -m src.tools.server`
        shop.tool_specs                                   # OpenAI-style specs for bind_tools
        result = await shop.call("lookup_order", {"order_id": 10482})

``in_process=True`` talks MCP to an in-process server (tests, faster eval); the
protocol, schemas and errors are the same as over stdio.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Optional

from mcp import Client
from mcp.client.stdio import StdioServerParameters

ROOT = Path(__file__).resolve().parents[2]
# Warn if the MCP server has not answered within this many seconds (env MCP_STARTUP_TIMEOUT_S).
STARTUP_WARN_S = float(os.environ.get("MCP_STARTUP_TIMEOUT_S", "30"))
TOOL_TIMEOUT_S = float(os.environ.get("MCP_TOOL_TIMEOUT_S", "60"))


def _vlog(msg: str) -> None:
    from src.llm import vlog
    vlog(msg)


@dataclass
class ToolResult:
    ok: bool
    text: str                                   # what the model sees
    data: Optional[dict[str, Any]] = None       # structured result, if the tool returned one


class ShopTools:
    def __init__(self, client: Client, tools: list[Any]):
        self._client = client
        self.tools = tools
        self.names = frozenset(t.name for t in tools)

    @property
    def tool_specs(self) -> list[dict[str, Any]]:
        """Tool definitions in the OpenAI function format that ``bind_tools`` accepts."""
        return [{"type": "function",
                 "function": {"name": t.name, "description": t.description or "",
                              "parameters": t.input_schema}} for t in self.tools]

    async def call(self, name: str, args: dict[str, Any]) -> ToolResult:
        if name not in self.names:
            return ToolResult(False, f"Unknown tool {name!r}. Available: {sorted(self.names)}")
        _vlog(f"tool {name}({json.dumps(args, ensure_ascii=False)[:120]}) ...")
        t0 = time.perf_counter()
        try:
            res = await asyncio.wait_for(self._client.call_tool(name, args), TOOL_TIMEOUT_S)
        except asyncio.TimeoutError:
            _vlog(f"tool {name} timed out after {TOOL_TIMEOUT_S:.0f}s")
            return ToolResult(False, f"Tool call failed: no answer from the shop server within {TOOL_TIMEOUT_S:.0f}s")
        except Exception as e:  # transport or protocol failure: report, don't crash the run
            return ToolResult(False, f"Tool call failed: {e}")
        _vlog(f"tool {name} {'ok' if not res.is_error else 'error'} in {time.perf_counter() - t0:.2f}s")
        text = "\n".join(getattr(c, "text", "") for c in res.content).strip()
        data = res.structured_content if isinstance(res.structured_content, dict) else None
        if data is not None and not res.is_error:
            # Same content as the server's pretty-printed text, on one line: about a third fewer
            # tokens for every tool result. Applies to both systems.
            text = json.dumps(data, ensure_ascii=False, separators=(", ", ": "))
        return ToolResult(not res.is_error, text, data)


@asynccontextmanager
async def connect_shop(db_path: Optional[str | Path] = None, *, in_process: bool = False,
                       docs_dir: Optional[str | Path] = None,
                       search: Optional[str] = None) -> AsyncIterator[ShopTools]:
    """``search``: the search_docs retriever (see src/tools/retrieval.py); None = server default."""
    if in_process:
        from src.tools.server import build_server
        from src.tools.shop import ShopDB

        shop_db = ShopDB(db_path, docs_dir=docs_dir, search=search)
        shop_db.warm_up()
        server: Any = build_server(shop_db)
    else:
        args = ["-m", "src.tools.server"]
        if db_path:
            args += ["--db", str(Path(db_path).resolve())]
        # The MCP stdio client does not pass most environment variables on, so resolve
        # $VOLTMARKT_SEARCH here and hand it to the server explicitly.
        search = search or os.environ.get("VOLTMARKT_SEARCH")
        if search:
            args += ["--search", search]
        server = StdioServerParameters(command=sys.executable, args=args, cwd=str(ROOT))
    how = "in-process" if in_process else f"subprocess: {sys.executable} -m src.tools.server"
    _vlog(f"starting MCP shop server ({how}) ...")
    t0 = time.perf_counter()
    watchdog = asyncio.create_task(_startup_watchdog(in_process))
    try:
        async with Client(server) as client:
            listing = await client.list_tools()
            watchdog.cancel()
            _vlog(f"MCP server ready in {time.perf_counter() - t0:.1f}s, tools: "
                  f"{', '.join(t.name for t in listing.tools)}")
            yield ShopTools(client, list(listing.tools))
    finally:
        watchdog.cancel()
    _vlog("MCP server stopped")


async def _startup_watchdog(in_process: bool) -> None:
    """The MCP handshake cannot be cancelled cleanly from outside, so say clearly that it is stuck."""
    await asyncio.sleep(STARTUP_WARN_S)
    hint = "" if in_process else (" Try --in-process (same tools, no subprocess), check for leftover python "
                                  "processes, or run `python -m src.tools.server` alone to see its error.")
    print(f"  ! The MCP shop server has not answered after {STARTUP_WARN_S:.0f}s.{hint}",
          file=sys.stderr, flush=True)
