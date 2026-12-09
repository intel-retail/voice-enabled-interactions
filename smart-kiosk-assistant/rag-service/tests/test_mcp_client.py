"""Tests for the agentic MCP client without a live MCP server."""

from __future__ import annotations

import asyncio
import sys
import types
from typing import Any
from types import SimpleNamespace

from agentic import mcp_client


def _run(coro: Any) -> Any:
    """Run an async test helper without depending on pytest-asyncio."""
    return asyncio.run(coro)


def _install_fake_mcp(monkeypatch, state: dict[str, Any]) -> None:
    """Install fake mcp modules used by mcp_client imports."""

    class _FakeStreamableHTTP:
        def __init__(self, url: str) -> None:
            self._url = url

        async def __aenter__(self):
            state["stream_urls"].append(self._url)
            return ("read", "write", None)

        async def __aexit__(self, exc_type, exc, tb) -> bool:
            state["stream_closes"] = state.get("stream_closes", 0) + 1
            return False

    class _FakeSession:
        def __init__(self, read: str, write: str) -> None:
            self.read = read
            self.write = write

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb) -> bool:
            return False

        async def initialize(self) -> None:
            delay = state.get("initialize_delay", 0.0)
            if delay:
                await asyncio.sleep(delay)
            state["initialized"] += 1

        async def list_tools(self):
            return SimpleNamespace(tools=state["tools"])

        async def call_tool(self, tool_name: str, arguments: dict[str, Any]):
            state["tool_calls"].append((tool_name, arguments))
            if state.get("call_tool_error") is not None:
                raise state["call_tool_error"]
            delay = state.get("call_tool_delay", 0.0)
            if delay:
                await asyncio.sleep(delay)
            return SimpleNamespace(content=state["result_content"])

    mcp_mod = types.ModuleType("mcp")
    mcp_mod.ClientSession = _FakeSession
    client_mod = types.ModuleType("mcp.client")
    stream_mod = types.ModuleType("mcp.client.streamable_http")
    stream_mod.streamablehttp_client = lambda url: _FakeStreamableHTTP(url)

    monkeypatch.setitem(sys.modules, "mcp", mcp_mod)
    monkeypatch.setitem(sys.modules, "mcp.client", client_mod)
    monkeypatch.setitem(sys.modules, "mcp.client.streamable_http", stream_mod)


def test_discover_tools_lists_mcp_tools(monkeypatch, reset_mcp_state) -> None:
    """discover_tools converts MCP list_tools result into MCPTool objects."""
    state = {
        "stream_urls": [],
        "initialized": 0,
        "tool_calls": [],
        "tools": [
            SimpleNamespace(
                name="place_order",
                description="Create a draft order",
                inputSchema={"type": "object", "properties": {"items": {"type": "array"}}},
            )
        ],
        "result_content": [],
    }
    _install_fake_mcp(monkeypatch, state)

    server = mcp_client.MCPServerConfig(name="core", url="http://mcp.local")
    tools = _run(mcp_client.discover_tools(server))

    assert state["stream_urls"] == ["http://mcp.local"]
    assert state["initialized"] == 1
    assert [tool.name for tool in tools] == ["place_order"]
    assert tools[0].server == "core"
    assert tools[0].to_function_schema()["parameters"]["properties"]["items"]["type"] == "array"


def test_call_tool_invokes_registered_tool_with_arguments(monkeypatch, reset_mcp_state) -> None:
    """call_tool uses the registered server and forwards args unchanged."""
    state = {
        "stream_urls": [],
        "initialized": 0,
        "tool_calls": [],
        "tools": [],
        "result_content": [SimpleNamespace(text='{"order_id":"ORD-1"}')],
    }
    _install_fake_mcp(monkeypatch, state)

    server = mcp_client.MCPServerConfig(name="core", url="http://mcp.local")
    mcp_client._servers["core"] = server
    mcp_client._tools["place_order"] = mcp_client.MCPTool(name="place_order", server="core")

    result = _run(mcp_client.call_tool("place_order", {"user_id": "u1", "items": []}))

    assert result == {"status": "success", "result": '{"order_id":"ORD-1"}'}
    assert state["stream_urls"] == ["http://mcp.local"]
    assert state["initialized"] == 1
    assert state["tool_calls"] == [("place_order", {"user_id": "u1", "items": []})]


def test_call_tool_times_out(monkeypatch, reset_mcp_state) -> None:
    """call_tool timeout returns an error payload instead of raising."""
    state = {
        "stream_urls": [],
        "initialized": 0,
        "tool_calls": [],
        "tools": [],
        "result_content": [SimpleNamespace(text="late")],
        "call_tool_delay": 0.05,
    }
    _install_fake_mcp(monkeypatch, state)

    server = mcp_client.MCPServerConfig(name="core", url="http://mcp.local", timeout=0.01)
    mcp_client._servers["core"] = server
    mcp_client._tools["confirm_order"] = mcp_client.MCPTool(name="confirm_order", server="core")

    assert _run(mcp_client.call_tool("confirm_order", {"order_id": "ORD-1"})) == {
        "error": "Tool confirm_order timed out"
    }


def test_call_tool_returns_error_payload_on_transport_failure(monkeypatch, reset_mcp_state) -> None:
    """MCP transport errors are returned to the agent, not raised."""
    state = {
        "stream_urls": [],
        "initialized": 0,
        "tool_calls": [],
        "tools": [],
        "result_content": [],
        "call_tool_error": RuntimeError("MCP unavailable"),
    }
    _install_fake_mcp(monkeypatch, state)

    server = mcp_client.MCPServerConfig(name="core", url="http://mcp.local")
    mcp_client._servers["core"] = server
    mcp_client._tools["confirm_order"] = mcp_client.MCPTool(name="confirm_order", server="core")

    assert _run(mcp_client.call_tool("confirm_order", {"order_id": "ORD-1"})) == {
        "error": "MCP unavailable"
    }


def _register_core(state: dict[str, Any], monkeypatch) -> None:
    _install_fake_mcp(monkeypatch, state)
    mcp_client._servers["core"] = mcp_client.MCPServerConfig(name="core", url="http://mcp.local")
    mcp_client._tools["view_cart"] = mcp_client.MCPTool(name="view_cart", server="core")


def _fresh_state(**extra: Any) -> dict[str, Any]:
    state = {
        "stream_urls": [],
        "initialized": 0,
        "tool_calls": [],
        "tools": [],
        "result_content": [SimpleNamespace(text="ok")],
    }
    state.update(extra)
    return state


def test_call_tool_reuses_one_session_across_calls(monkeypatch, reset_mcp_state) -> None:
    """Calls share one session (no per-call initialize/DELETE), even from other tasks."""
    monkeypatch.setattr(mcp_client.agent_cfg, "MCP_REUSE_SESSION", True)
    state = _fresh_state()
    _register_core(state, monkeypatch)

    async def _scenario() -> list[Any]:
        first = await mcp_client.call_tool("view_cart", {})
        others = await asyncio.gather(
            asyncio.create_task(mcp_client.call_tool("view_cart", {"n": 2})),
            asyncio.create_task(mcp_client.call_tool("view_cart", {"n": 3})),
        )
        closes_before = state.get("stream_closes", 0)
        await mcp_client.close_sessions()
        return [first, *others, closes_before]

    *results, closes_before = _run(_scenario())

    assert all(r == {"status": "success", "result": "ok"} for r in results)
    assert state["initialized"] == 1
    assert state["stream_urls"] == ["http://mcp.local"]
    assert len(state["tool_calls"]) == 3
    assert closes_before == 0
    assert state["stream_closes"] == 1


def test_call_tool_reconnects_after_failure(monkeypatch, reset_mcp_state) -> None:
    """A failed call drops the session; the next call opens a new one."""
    monkeypatch.setattr(mcp_client.agent_cfg, "MCP_REUSE_SESSION", True)
    state = _fresh_state(call_tool_error=RuntimeError("transport closed"))
    _register_core(state, monkeypatch)

    async def _scenario() -> tuple[Any, Any]:
        failed = await mcp_client.call_tool("view_cart", {})
        state["call_tool_error"] = None
        recovered = await mcp_client.call_tool("view_cart", {})
        await mcp_client.close_sessions()
        return failed, recovered

    failed, recovered = _run(_scenario())

    assert failed == {"error": "transport closed"}
    assert recovered == {"status": "success", "result": "ok"}
    assert state["initialized"] == 2


def test_reconnect_never_returns_the_closed_session(monkeypatch, reset_mcp_state) -> None:
    """While a reconnect is pending, a concurrent get() must not see the dead session."""
    state = _fresh_state()
    _install_fake_mcp(monkeypatch, state)
    holder = mcp_client._PersistentSession(
        mcp_client.MCPServerConfig(name="core", url="http://mcp.local")
    )

    async def _scenario() -> tuple[Any, Any, Any]:
        old = await holder.get()
        holder._stop.set()  # owner ends while idle; _session still points at it
        await holder._task
        state["initialize_delay"] = 0.05
        first = asyncio.create_task(holder.get())
        await asyncio.sleep(0)  # let it publish the pending owner task
        second = await holder.get()
        new = await first
        await holder.close()
        return old, new, second

    old, new, second = _run(_scenario())

    assert second is new
    assert second is not old


def test_late_failure_from_superseded_session_keeps_replacement(monkeypatch, reset_mcp_state) -> None:
    """A failure on an old session must not close the session that replaced it."""
    state = _fresh_state()
    _install_fake_mcp(monkeypatch, state)
    holder = mcp_client._PersistentSession(
        mcp_client.MCPServerConfig(name="core", url="http://mcp.local")
    )

    async def _scenario() -> tuple[Any, Any, int, Any]:
        old = await holder.get()
        holder.invalidate(old, "first failure")
        replacement = await holder.get()
        await asyncio.sleep(0)
        closes = state.get("stream_closes", 0)
        holder.invalidate(old, "late failure from the old session")
        await asyncio.sleep(0)
        current = await holder.get()
        await holder.close()
        return replacement, current, closes, state.get("stream_closes", 0) - 1

    replacement, current, closes_before, closes_after = _run(_scenario())

    assert current is replacement
    assert closes_after == closes_before
    assert state["initialized"] == 2


def test_timeout_during_initialize_releases_pending_transport(monkeypatch, reset_mcp_state) -> None:
    """A tool timing out during setup cancels the pending owner instead of leaking it."""
    monkeypatch.setattr(mcp_client.agent_cfg, "MCP_REUSE_SESSION", True)
    state = _fresh_state(initialize_delay=5.0)
    _register_core(state, monkeypatch)
    mcp_client._servers["core"].timeout = 0.05

    async def _scenario() -> tuple[Any, Any]:
        result = await mcp_client.call_tool("view_cart", {})
        holder = mcp_client._sessions["core"]
        await asyncio.sleep(0.01)  # let the cancelled owner unwind
        return result, holder

    result, holder = _run(_scenario())

    assert result == {"error": "Tool view_cart timed out"}
    assert holder._task is None
    assert not holder._retiring
    assert state.get("stream_closes", 0) == len(state["stream_urls"]) == 1


def test_call_tool_per_call_session_when_reuse_disabled(monkeypatch, reset_mcp_state) -> None:
    """AGENT_MCP_REUSE_SESSION=false keeps the old open/close-per-call behaviour."""
    monkeypatch.setattr(mcp_client.agent_cfg, "MCP_REUSE_SESSION", False)
    state = _fresh_state()
    _register_core(state, monkeypatch)

    async def _scenario() -> None:
        await mcp_client.call_tool("view_cart", {})
        await mcp_client.call_tool("view_cart", {})

    _run(_scenario())

    assert state["initialized"] == 2
    assert state["stream_closes"] == 2


# ---------------------------------------------------------------------------
# Tool description compaction (prefill reduction)
# ---------------------------------------------------------------------------

_REAL_DOCSTRING = """List the menu categories available, with how many items each holds.

    Use this when the customer asks what the restaurant serves in general
    ("what do you have?", "show me the menu") without naming a category.

    Args:
        category: One of: burgers, pizza, wraps, sides, beverages, desserts.

    Returns:
        One ``{category, item_count}`` entry per category, alphabetically.
    """


def test_compact_drops_returns_section_and_keeps_args(monkeypatch) -> None:
    """The Args block steers argument filling and must survive compaction."""
    monkeypatch.setattr(mcp_client.agent_cfg, "COMPACT_TOOL_DESCRIPTIONS", True)
    out = mcp_client.compact_tool_description(_REAL_DOCSTRING)
    assert "Returns:" not in out
    assert "item_count} entry per category" not in out
    assert "Args:" in out
    assert "burgers, pizza, wraps" in out
    assert out.startswith("List the menu categories available")
    assert len(out) < len(_REAL_DOCSTRING)


def test_compact_strips_every_trailing_section_kind(monkeypatch) -> None:
    """Raises/Yields/Example/Note headings are dropped like Returns."""
    monkeypatch.setattr(mcp_client.agent_cfg, "COMPACT_TOOL_DESCRIPTIONS", True)
    for heading in ("Returns", "Return", "Raises", "Yields", "Example",
                    "Examples", "Note", "Notes"):
        doc = f"Do the thing.\n\n    {heading}:\n        Something verbose.\n"
        assert mcp_client.compact_tool_description(doc) == "Do the thing."


def test_compact_is_a_noop_without_a_section_heading(monkeypatch) -> None:
    """A docstring with no trailing section is returned unchanged."""
    monkeypatch.setattr(mcp_client.agent_cfg, "COMPACT_TOOL_DESCRIPTIONS", True)
    doc = "Confirm the customer's active order."
    assert mcp_client.compact_tool_description(doc) == doc


def test_compact_does_not_match_inline_prose(monkeypatch) -> None:
    """'Returns:' only counts as a heading on its own line."""
    monkeypatch.setattr(mcp_client.agent_cfg, "COMPACT_TOOL_DESCRIPTIONS", True)
    doc = "Cancel an order. Returns: nothing useful when already cancelled."
    assert mcp_client.compact_tool_description(doc) == doc


def test_compact_keeps_original_when_truncation_would_empty_it(monkeypatch) -> None:
    """A docstring that is only a Returns block still has to describe the tool."""
    monkeypatch.setattr(mcp_client.agent_cfg, "COMPACT_TOOL_DESCRIPTIONS", True)
    doc = "Returns:\n    The order id.\n"
    assert mcp_client.compact_tool_description(doc) == doc


def test_compact_disabled_returns_full_docstring(monkeypatch) -> None:
    """The flag falls back to the previous behaviour with no rebuild."""
    monkeypatch.setattr(mcp_client.agent_cfg, "COMPACT_TOOL_DESCRIPTIONS", False)
    assert mcp_client.compact_tool_description(_REAL_DOCSTRING) == _REAL_DOCSTRING


def test_compact_handles_empty_description(monkeypatch) -> None:
    """Tools may legitimately carry no description at all."""
    monkeypatch.setattr(mcp_client.agent_cfg, "COMPACT_TOOL_DESCRIPTIONS", True)
    assert mcp_client.compact_tool_description("") == ""


def test_function_schema_uses_the_compacted_description(monkeypatch) -> None:
    """to_function_schema is the path that reaches the LLM tool schema."""
    monkeypatch.setattr(mcp_client.agent_cfg, "COMPACT_TOOL_DESCRIPTIONS", True)
    tool = mcp_client.MCPTool(
        name="list_categories", server="core", description=_REAL_DOCSTRING
    )
    schema = tool.to_function_schema()
    assert schema["description"].startswith("[MCP:core] List the menu categories")
    assert "Returns:" not in schema["description"]
    assert tool.description == _REAL_DOCSTRING  # source of truth untouched
