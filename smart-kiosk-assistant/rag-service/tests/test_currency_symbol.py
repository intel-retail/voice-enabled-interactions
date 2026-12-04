"""Tests that replies built in code use the menu's currency symbol.

The symbol comes from the menu's reply_templates.yaml (``currency_symbol``),
read through ``domain_config.get_currency_symbol()``. These lines used to say
"rupees" whatever the menu was.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from agentic import domain_config
from plugins.kiosk import menu_guard
from plugins.kiosk import ordering_agent
from plugins.kiosk import price_guard
from plugins.kiosk.ordering_agent import OrderingAgent


def _mcp_envelope(payload: dict[str, Any]) -> dict[str, Any]:
    return {"status": "success", "result": json.dumps(payload)}


@pytest.fixture
def dollars(monkeypatch) -> None:
    monkeypatch.setattr(domain_config, "get_currency_symbol", lambda: "$")


@pytest.fixture(autouse=True)
def fresh_turn() -> None:
    menu_guard.begin_turn()
    price_guard.begin_turn()


def test_menu_guard_alternatives_use_symbol(dollars) -> None:
    menu_guard.record_tool_result("place_order", _mcp_envelope({
        "error": "'sushi platter' is not on the menu.",
        "available_products": [
            {"product_id": "BURGER-002", "name": "Ranger Classic Burger", "price": 4.79},
            {"product_id": "SIDE-002", "name": "Ranger Fries, Medium", "price": 2.5},
        ],
    }))

    refusal = menu_guard.build_refusal()

    assert "Ranger Classic Burger at $4.79" in refusal
    assert "Ranger Fries, Medium at $2.50" in refusal
    assert "rupee" not in refusal


class TestPriceGuardDollars:
    def test_wrong_dollar_total_is_corrected(self) -> None:
        price_guard.record_tool_result("place_order", _mcp_envelope({"total": 12.47}))
        corrected, changed = price_guard.validate_reply("Got it. Your total is now $13.47.")
        assert changed is True
        assert corrected == "Got it. Your total is now $12.47."

    def test_right_dollar_total_is_untouched(self) -> None:
        price_guard.record_tool_result("place_order", _mcp_envelope({"total": 12.47}))
        reply = "Got it. Your total is now $12.47."
        assert price_guard.validate_reply(reply) == (reply, False)

    def test_wrong_dollar_total_is_held_back(self) -> None:
        price_guard.record_tool_result("place_order", _mcp_envelope({"total": 12.47}))
        assert price_guard.mismatched("Your total is now $13.47,") is True


def _agent(monkeypatch) -> OrderingAgent:
    monkeypatch.setattr(ordering_agent, "get_all_tools", lambda: {"dummy": object()})
    agent = OrderingAgent()
    agent._bootstrapped = True
    agent._agent = SimpleNamespace(name="kiosk_ordering_agent")
    return agent


@pytest.mark.parametrize(
    ("symbol", "total", "expected"),
    [("$", 12.5, " The total is $12.50."), ("₹", 169.0, " The total is ₹169.")],
)
def test_deterministic_confirm_uses_symbol(monkeypatch, symbol, total, expected) -> None:
    pytest.importorskip("google.adk")
    monkeypatch.setattr(domain_config, "get_currency_symbol", lambda: symbol)
    agent = _agent(monkeypatch)
    confirmed = _mcp_envelope({"order_id": 7, "status": "confirmed", "total": total})
    monkeypatch.setattr(ordering_agent, "call_tool", AsyncMock(return_value=confirmed))

    spoken = asyncio.run(agent._force_confirm("u1", "s1"))

    assert expected in spoken
    assert "rupee" not in spoken
