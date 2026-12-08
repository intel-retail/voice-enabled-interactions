"""MCP client — discovers tools on the kiosk-core MCP server and invokes them.

Uses the official ``mcp`` Python library with streamable-HTTP transport.

The transport's ``anyio.TaskGroup`` must be entered and exited in the same
asyncio task, otherwise it raises
``RuntimeError: Attempted to exit cancel scope in a different task``.
``discover_tools`` therefore uses a one-shot session. ``call_tool`` reuses one
session per server (``AGENT_MCP_REUSE_SESSION``), whose enter/exit is owned by
a dedicated background task (``_PersistentSession``); callers only send
requests over it. This avoids an initialize + HTTP DELETE per tool call, which
made the server log ``ClosedResourceError`` on every call.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

from agentic import config as agent_cfg

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tool description compaction
# ---------------------------------------------------------------------------

# Google-style docstring sections that describe the *result* of a call rather
# than how to choose or invoke the tool. Everything from the first such heading
# to the end of the docstring is dropped; the summary and the "Args:" block
# (which do steer tool selection and argument filling) are always kept.
_TRAILING_DOC_SECTION_RE = re.compile(
    r"^[ \t]*(?:Returns|Return|Raises|Yields|Example|Examples|Note|Notes)"
    r"[ \t]*:[ \t]*$",
    re.MULTILINE,
)


def compact_tool_description(description: str) -> str:
    """Drop result-describing sections from an MCP tool docstring.

    The LLM only needs to know *when* to call a tool and *how* to fill its
    arguments; it receives the actual payload after the call, so the docstring's
    ``Returns:``/``Raises:`` prose is dead prefill weight re-sent on every LLM
    round-trip.

    Args:
        description: The raw tool description (a Google-style docstring).

    Returns:
        The description truncated at the first result-describing section
        heading, with trailing whitespace removed. Returned unchanged when
        ``AGENT_COMPACT_TOOL_DESCRIPTIONS`` is disabled, when no such heading is
        present, or when truncation would leave nothing behind.
    """
    if not agent_cfg.COMPACT_TOOL_DESCRIPTIONS or not description:
        return description
    match = _TRAILING_DOC_SECTION_RE.search(description)
    if match is None:
        return description
    trimmed = description[: match.start()].rstrip()
    # A docstring that is *only* a "Returns:" block still has to describe the
    # tool somehow; keep the original rather than hand the model an empty string.
    return trimmed or description


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class MCPTool:
    name: str
    server: str
    description: str = ""
    input_schema: dict = field(default_factory=dict)

    @property
    def prompt_description(self) -> str:
        """The description as the LLM should see it, minus result prose."""
        return compact_tool_description(self.description)

    def to_function_schema(self) -> dict:
        return {
            "name": self.name,
            "description": f"[MCP:{self.server}] {self.prompt_description}",
            "parameters": self.input_schema or {"type": "object", "properties": {}},
        }


@dataclass
class MCPServerConfig:
    name: str
    url: str
    enabled: bool = True
    timeout: float = 30.0
    description: str = ""


# ---------------------------------------------------------------------------
# Module-level registries
# ---------------------------------------------------------------------------

_servers: dict[str, MCPServerConfig] = {}
_tools: dict[str, MCPTool] = {}


# ---------------------------------------------------------------------------
# Persistent session
# ---------------------------------------------------------------------------


class _PersistentSession:
    """One reusable MCP ``ClientSession`` for a server.

    A background task enters the transport and session contexts, publishes the
    initialised session, and waits for ``close()``. Entering and exiting stay
    in that one task, as anyio requires. If the transport dies, the owner task
    ends and the next ``get()`` reconnects. The state is bound to the event
    loop it was created on and is rebuilt if a different loop asks for it.
    """

    def __init__(self, server: MCPServerConfig) -> None:
        self._server = server
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock: asyncio.Lock | None = None
        self._task: asyncio.Task | None = None
        self._stop: asyncio.Event | None = None
        self._session: Any = None
        # Owner tasks that were dropped but may still be unwinding; close()
        # cancels any that remain so no transport outlives the service.
        self._retiring: set[asyncio.Task] = set()

    def _alive(self, loop: asyncio.AbstractEventLoop) -> bool:
        return (
            self._session is not None
            and self._loop is loop
            and self._task is not None
            and not self._task.done()
        )

    def _retire(self, task: asyncio.Task | None, *, cancel: bool) -> None:
        """Stop tracking ``task`` as the owner and let it finish in the background."""
        if task is None or task.done():
            return
        if cancel:
            task.cancel()
        self._retiring.add(task)
        task.add_done_callback(self._retiring.discard)

    async def get(self) -> Any:
        """Return the live session, connecting first if needed."""
        loop = asyncio.get_running_loop()
        if self._alive(loop):
            return self._session
        if self._loop is not loop:
            self._loop = loop
            self._lock = asyncio.Lock()
            self._task = None
            self._session = None
        assert self._lock is not None
        async with self._lock:
            if self._alive(loop):
                return self._session
            # The previous owner has ended; its session is closed. Clear it
            # before publishing a new pending task so a concurrent get() can't
            # pass _alive() and hand out the closed session.
            self._session = None
            ready: asyncio.Future = loop.create_future()
            stop = asyncio.Event()
            task = loop.create_task(
                self._own(ready, stop), name=f"mcp-session-{self._server.name}"
            )
            self._stop = stop
            self._task = task
            try:
                session = await asyncio.shield(ready)
            except BaseException:
                # Setup failed, or the caller timed out during transport setup
                # or initialize(). Cancel the owner rather than just dropping
                # it, otherwise its pending transport is never released.
                if self._task is task:
                    self._task = None
                    self._stop = None
                self._retire(task, cancel=True)
                raise
            self._session = session
            logger.info("[MCP] Opened persistent session to %s", self._server.name)
            return session

    async def _own(self, ready: asyncio.Future, stop: asyncio.Event) -> None:
        from contextlib import AsyncExitStack
        from mcp.client.streamable_http import streamablehttp_client
        from mcp import ClientSession

        try:
            async with AsyncExitStack() as stack:
                read, write, _ = await stack.enter_async_context(
                    streamablehttp_client(self._server.url)
                )
                session = await stack.enter_async_context(ClientSession(read, write))
                await session.initialize()
                if ready.done():
                    return
                ready.set_result(session)
                await stop.wait()
        except Exception as exc:
            if not ready.done():
                ready.set_exception(exc)
            else:
                logger.warning("[MCP] Persistent session to %s ended: %s", self._server.name, exc)

    def invalidate(self, session: Any, reason: str) -> None:
        """Drop ``session`` if it is still current; the next ``get()`` reconnects.

        Failures are tied to the session the failing call used. A late failure
        from a superseded session is ignored so it cannot close a healthy
        replacement and interrupt its in-flight calls.
        """
        if session is None or session is not self._session:
            return
        logger.warning("[MCP] Dropping session to %s: %s", self._server.name, reason)
        self._session = None
        if self._stop is not None:
            self._stop.set()
        self._retire(self._task, cancel=False)
        self._task = None
        self._stop = None

    async def close(self) -> None:
        """Close the session cleanly (HTTP DELETE happens once, here)."""
        task = self._task
        self._session = None
        if self._stop is not None:
            self._stop.set()
        self._task = None
        self._stop = None
        if task is not None and not task.done():
            try:
                await asyncio.wait_for(task, timeout=self._server.timeout)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                task.cancel()
            except Exception:  # noqa: BLE001 - teardown is best effort
                pass
        for pending in list(self._retiring):
            pending.cancel()
        if self._retiring:
            await asyncio.gather(*self._retiring, return_exceptions=True)
        self._retiring.clear()


_sessions: dict[str, _PersistentSession] = {}


def _persistent_session(server: MCPServerConfig) -> _PersistentSession:
    holder = _sessions.get(server.name)
    if holder is None:
        holder = _PersistentSession(server)
        _sessions[server.name] = holder
    return holder


async def close_sessions() -> None:
    """Close every persistent MCP session (call on service shutdown)."""
    holders = list(_sessions.values())
    _sessions.clear()
    for holder in holders:
        await holder.close()


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


def load_mcp_config(config_path: str) -> list[MCPServerConfig]:
    """Parse mcp_servers.json and return enabled server configs."""
    import json
    from pathlib import Path

    path = Path(config_path)
    if not path.exists():
        logger.warning("[MCP] Config not found at %s — no MCP tools loaded", config_path)
        return []

    with path.open() as fh:
        data = json.load(fh)

    configs = []
    for srv in data.get("servers", []):
        if not srv.get("enabled", True):
            logger.debug("[MCP] Server %s is disabled — skipping", srv.get("name"))
            continue
        configs.append(
            MCPServerConfig(
                name=srv["name"],
                url=srv["url"],
                enabled=True,
                timeout=float(srv.get("timeout", 30.0)),
                description=srv.get("description", ""),
            )
        )
    logger.info("[MCP] Loaded %d enabled server(s) from %s", len(configs), config_path)
    return configs


# ---------------------------------------------------------------------------
# Tool discovery & invocation
# ---------------------------------------------------------------------------


async def discover_tools(server: MCPServerConfig) -> list[MCPTool]:
    """Discover available tools using a fresh per-call session.

    Same rationale as ``call_tool``: keep the streamable-HTTP session
    lifecycle contained in a single asyncio task to avoid anyio
    cancel-scope errors.
    """
    from contextlib import AsyncExitStack
    from mcp.client.streamable_http import streamablehttp_client
    from mcp import ClientSession

    tools: list[MCPTool] = []
    try:
        async with AsyncExitStack() as stack:
            read, write, _ = await stack.enter_async_context(
                streamablehttp_client(server.url)
            )
            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            result = await asyncio.wait_for(session.list_tools(), timeout=server.timeout)
            for tool in result.tools:
                schema = {}
                if hasattr(tool, "inputSchema"):
                    schema = tool.inputSchema if isinstance(tool.inputSchema, dict) else {}
                elif hasattr(tool, "input_schema"):
                    schema = tool.input_schema if isinstance(tool.input_schema, dict) else {}
                tools.append(MCPTool(
                    name=tool.name,
                    server=server.name,
                    description=tool.description or "",
                    input_schema=schema,
                ))
        logger.info("[MCP] Discovered %d tool(s) on server %s: %s",
                    len(tools), server.name, [t.name for t in tools])
    except asyncio.TimeoutError:
        logger.error("[MCP] Tool discovery from %s timed out after %.0fs", server.name, server.timeout)
    except Exception as exc:
        logger.error("[MCP] Failed to discover tools from %s (%s): %s", server.name, server.url, exc)
    return tools


async def call_tool(tool_name: str, arguments: dict[str, Any]) -> Any:
    """Invoke a tool on its registered MCP server.

    With ``AGENT_MCP_REUSE_SESSION`` (default) the call goes over the server's
    persistent session; any error or timeout drops that session so the next
    call reconnects. Otherwise a fresh session is opened and closed inside
    this task.
    """
    from contextlib import AsyncExitStack
    from mcp.client.streamable_http import streamablehttp_client
    from mcp import ClientSession

    from agentic import llm_metrics

    tool = _tools.get(tool_name)
    if tool is None:
        raise ValueError(f"MCP tool not found: {tool_name}")

    server = _servers.get(tool.server)
    if server is None:
        raise ValueError(f"MCP server not found: {tool.server}")

    logger.info("[MCP] Calling tool=%s on server=%s args=%s", tool_name, tool.server, arguments)

    def _to_payload(result: Any) -> dict[str, Any]:
        content = result.content or []
        text = "\n".join(
            c.text for c in content
            if hasattr(c, "text") and c.text
        )
        logger.info("[MCP] Tool=%s result=%s", tool_name, text[:200])
        return {"status": "success", "result": text or str(content)}

    async def _invoke_per_call() -> Any:
        async with AsyncExitStack() as stack:
            read, write, _ = await stack.enter_async_context(
                streamablehttp_client(server.url)
            )
            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            return _to_payload(await session.call_tool(tool_name, arguments))

    holder = _persistent_session(server) if agent_cfg.MCP_REUSE_SESSION else None

    # The persistent session this call actually used, so a failure only
    # invalidates that session and never a replacement opened meanwhile.
    used_session: Any = None

    async def _invoke_persistent() -> Any:
        nonlocal used_session
        assert holder is not None
        used_session = await holder.get()
        return _to_payload(await used_session.call_tool(tool_name, arguments))

    invoke = _invoke_persistent if holder is not None else _invoke_per_call

    start = time.monotonic()
    try:
        return await asyncio.wait_for(invoke(), timeout=server.timeout)
    except asyncio.TimeoutError:
        logger.error("[MCP] Tool=%s timed out after %.0fs", tool_name, server.timeout)
        if holder is not None:
            holder.invalidate(used_session, f"tool {tool_name} timed out")
        return {"error": f"Tool {tool_name} timed out"}
    except Exception as exc:
        logger.error("[MCP] Tool=%s call failed: %s", tool_name, exc)
        if holder is not None:
            holder.invalidate(used_session, f"tool {tool_name} failed: {exc}")
        return {"error": str(exc)}
    finally:
        # Recorded for every outcome (success, timeout, transport error): a
        # slow *failing* call is just as relevant to the "where did the 4s
        # go" question as a slow successful one.
        llm_metrics.record_mcp((time.monotonic() - start) * 1000)


async def bootstrap_mcp_tools(config_path: str) -> dict[str, MCPTool]:
    """Load config, discover all tools, populate module-level registries."""
    global _servers, _tools
    server_configs = load_mcp_config(config_path)
    for srv in server_configs:
        _servers[srv.name] = srv
        for tool in await discover_tools(srv):
            _tools[tool.name] = tool

    logger.info("[MCP] Bootstrap complete — %d tool(s) available: %s", len(_tools), list(_tools))
    return _tools


def get_all_tools() -> dict[str, MCPTool]:
    return dict(_tools)

