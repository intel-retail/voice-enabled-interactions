"""Tests for adding the offered item when the customer accepts an upsell."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from plugins.kiosk import ordering_agent
from plugins.kiosk import upsell_accept
from plugins.kiosk.ordering_agent import OrderingAgent

_OFFER_TURN = (
    "Got it. A classic chicken burger. Your total is now ₹169. "
    "Would you also like Classic French Fries (Regular) (₹89)?"
)


def _history(*assistant: str) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for text in assistant:
        out.append({"role": "user", "content": "I'd like to order a classic chicken burger."})
        out.append({"role": "assistant", "content": text})
    return out


class TestOfferedItem:
    def test_name_with_its_own_parentheses(self) -> None:
        assert upsell_accept.offered_item(_history(_OFFER_TURN)) == "Classic French Fries (Regular)"

    def test_other_currency_and_comma_in_name(self) -> None:
        turn = "Got it. Your total is now $4.28. Would you also like Fountain Drink, Medium ($1.79)?"
        assert upsell_accept.offered_item(_history(turn)) == "Fountain Drink, Medium"

    def test_no_offer_in_last_assistant_turn(self) -> None:
        hist = _history(_OFFER_TURN, "Your total is now ₹258. Would you like anything else?")
        assert upsell_accept.offered_item(hist) is None

    def test_empty_history(self) -> None:
        assert upsell_accept.offered_item(None) is None
        assert upsell_accept.offered_item([]) is None


class TestIsAcceptance:
    @pytest.mark.parametrize(
        "message",
        [
            "Yes, please go ahead and add that.",
            "Yes",
            "yes please",
            "Sure, add that",
            "I'll take it",
            "Okay",
            "Go ahead",
            "Yeah, add that too, thanks",
        ],
    )
    def test_whole_utterance_acceptance(self, message: str) -> None:
        assert upsell_accept.is_acceptance(message)

    @pytest.mark.parametrize(
        "message",
        [
            "Thank you",
            "No thanks",
            "No",
            "Yes, and a coke",
            "Yes but make it large",
            "Add a coke",
            "Yes, confirm my order",
            "Go ahead and confirm",
            "What size is it?",
            "",
            " . ",
        ],
    )
    def test_anything_else_does_not_match(self, message: str) -> None:
        assert not upsell_accept.is_acceptance(message)


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


def _agent(monkeypatch) -> OrderingAgent:
    monkeypatch.setattr(ordering_agent, "get_all_tools", lambda: {"dummy": object()})
    agent = OrderingAgent()
    agent._bootstrapped = True
    agent._agent = SimpleNamespace(name="kiosk_ordering_agent")
    return agent


def _place_order_result() -> dict[str, Any]:
    payload = {
        "order_id": 1,
        "status": "draft",
        "total": 258.0,
        "items": [
            {"product_id": "burger", "name": "Classic Chicken Burger", "quantity": 1},
            {"product_id": "fries", "name": "Classic French Fries (Regular)", "quantity": 1},
        ],
        "just_added": [{"name": "Classic French Fries (Regular)", "quantity": 1}],
        "upsell_suggestions": [],
    }
    return {"status": "success", "result": json.dumps(payload)}


def test_chat_accept_adds_offered_item(monkeypatch) -> None:
    """"Yes, add that" after an offer adds that item in code, with no LLM call."""
    pytest.importorskip("google.adk")
    agent = _agent(monkeypatch)
    fake_call_tool = AsyncMock(return_value=_place_order_result())
    monkeypatch.setattr(ordering_agent, "call_tool", fake_call_tool)

    result = _run(agent.chat(
        message="Yes, please go ahead and add that.",
        session_id="s1", user_id="u1", history=_history(_OFFER_TURN),
    ))

    fake_call_tool.assert_awaited_once_with("place_order", {
        "user_id": "u1",
        "items": [{"product_id": "Classic French Fries (Regular)", "quantity": 1}],
        "dry_run": False,
    })
    assert result["tool_calls"] == ["place_order"]
    assert result["llm_calls"] == 0
    assert "Classic French Fries (Regular)" in result["reply"]
    assert agent._cart_states["s1"].known_items[-1]["product_id"] == "fries"


def test_chat_accept_falls_through_when_add_fails(monkeypatch) -> None:
    """A rejected add is not spoken as a success; the turn goes to the normal path."""
    pytest.importorskip("google.adk")
    agent = _agent(monkeypatch)
    rejected = {"status": "success", "result": json.dumps({"error": "not on the menu"})}
    monkeypatch.setattr(ordering_agent, "call_tool", AsyncMock(return_value=rejected))

    spoken = _run(agent._accept_upsell("Classic French Fries (Regular)", "u1", "s1"))

    assert spoken == ""
    assert "s1" not in agent._cart_states


def test_chat_yes_without_offer_does_not_add(monkeypatch) -> None:
    """A "yes" when the last turn made no offer never adds anything by itself."""
    pytest.importorskip("google.adk")
    agent = _agent(monkeypatch)
    accept = AsyncMock(return_value="should not be called")
    monkeypatch.setattr(agent, "_accept_upsell", accept)
    monkeypatch.setattr(ordering_agent.directive_mode, "DIRECTIVE_MODE", False)
    monkeypatch.setattr(agent, "_ensure_session", AsyncMock(side_effect=RuntimeError("normal path")))

    with pytest.raises(RuntimeError, match="normal path"):
        _run(agent.chat(
            message="Yes",
            session_id="s1", user_id="u1",
            history=_history("Your total is now ₹169. Would you like anything else?"),
        ))
    accept.assert_not_awaited()


class TestDeclineOfOffer:
    """"No, thank you." to an offer turns down the item; it does not close the order."""

    @pytest.mark.parametrize("message", ["No, thank you.", "No thanks", "Nope", "I'm good", "No"])
    def test_plain_decline_does_not_close(self, message: str) -> None:
        assert not upsell_accept.closes_order(message)

    @pytest.mark.parametrize(
        "message",
        ["No thanks, that's all.", "That's it", "Nothing else", "I'm all done", "I'm all set", "No, check out",
         "No, that'll do it."],
    )
    def test_done_words_close(self, message: str) -> None:
        assert upsell_accept.closes_order(message)

    def _agent_with_cart(self, monkeypatch) -> tuple[OrderingAgent, AsyncMock]:
        agent = _agent(monkeypatch)
        # The decline paths run after the ADK session is seeded from history.
        agent._session_service = SimpleNamespace(get_session=AsyncMock(return_value=object()))
        cart = ordering_agent._CartState()
        cart.known_items = [{"product_id": "BURGER-002", "quantity": 1}]
        agent._cart_states["session-1"] = cart
        confirm = AsyncMock(return_value="Your order is confirmed. Enjoy your meal!")
        monkeypatch.setattr(agent, "_force_confirm", confirm)
        return agent, confirm

    def test_no_thank_you_after_offer_asks_anything_else(self, monkeypatch) -> None:
        # Live session, Nov 27th, 2026: this confirmed the order.
        pytest.importorskip("google.adk")
        agent, confirm = self._agent_with_cart(monkeypatch)
        offer = "Got it. Your total is now $7.28. Would you also like Ranger Onion Rings?"
        result = _run(agent.chat(message="No, thank you.", session_id="session-1",
                                 user_id="user-1", history=_history(offer)))
        confirm.assert_not_awaited()
        assert result["reply"] == upsell_accept.OFFER_DECLINED_REPLY
        assert result["tool_calls"] == []

    def test_next_no_closes_the_order(self, monkeypatch) -> None:
        pytest.importorskip("google.adk")
        agent, confirm = self._agent_with_cart(monkeypatch)
        result = _run(agent.chat(message="No, thank you.", session_id="session-1", user_id="user-1",
                                 history=_history(upsell_accept.OFFER_DECLINED_REPLY)))
        confirm.assert_awaited_once()
        assert result["tool_calls"] == ["confirm_active_order"]

    def test_done_words_after_offer_close(self, monkeypatch) -> None:
        pytest.importorskip("google.adk")
        agent, confirm = self._agent_with_cart(monkeypatch)
        offer = "Got it. Your total is now $7.28. Would you also like Ranger Onion Rings?"
        _run(agent.chat(message="Nothing else, thanks.", session_id="session-1",
                        user_id="user-1", history=_history(offer)))
        confirm.assert_awaited_once()


def test_thatll_do_it_is_a_whole_utterance_decline() -> None:
    # Live session, Nov 27th, 2026: missed, so the LLM took 6 s to confirm.
    assert ordering_agent._DECLINE_CLOSE_RE.match("No, that'll do it.")
    assert ordering_agent._DECLINE_CLOSE_RE.match("That will do.")


class TestDeclineOfConfirm:
    """"No, thank you." to "Would you like to confirm your order?" leaves the order open."""

    _ASK = "Got it. Your total is now $7.28. " + ordering_agent._UNCONFIRMED_TAIL

    @pytest.mark.parametrize("message", ["No, thank you.", "No thanks", "Nope", "No"])
    def test_no_to_confirm_question(self, message: str) -> None:
        assert upsell_accept.declines_confirm(message, _history(self._ASK))

    @pytest.mark.parametrize("message", ["I'm good", "That's all", "No, check out"])
    def test_done_words_are_not_a_decline(self, message: str) -> None:
        assert not upsell_accept.declines_confirm(message, _history(self._ASK))

    def test_no_after_anything_else_is_not_a_confirm_decline(self) -> None:
        history = _history("Your total is now $7.28. Would you like anything else?")
        assert not upsell_accept.declines_confirm("No, thank you.", history)

    def test_chat_no_thank_you_leaves_order_open(self, monkeypatch) -> None:
        pytest.importorskip("google.adk")
        agent, confirm = TestDeclineOfOffer._agent_with_cart(None, monkeypatch)
        result = _run(agent.chat(message="No, thank you.", session_id="session-1",
                                 user_id="user-1", history=_history(self._ASK)))
        confirm.assert_not_awaited()
        assert result["reply"] == upsell_accept.CONFIRM_DECLINED_REPLY
        assert result["tool_calls"] == []

    def test_chat_nothing_else_still_confirms(self, monkeypatch) -> None:
        pytest.importorskip("google.adk")
        agent, confirm = TestDeclineOfOffer._agent_with_cart(None, monkeypatch)
        _run(agent.chat(message="Nothing else, thanks.", session_id="session-1",
                        user_id="user-1", history=_history(self._ASK)))
        confirm.assert_awaited_once()
