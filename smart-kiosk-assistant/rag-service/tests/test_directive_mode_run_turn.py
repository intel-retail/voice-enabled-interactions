"""Unit tests for ``plugins.kiosk.directive_mode.run_turn``.

``run_turn`` drives one streaming directive-mode ordering turn: prose is
released to TTS sentence-by-sentence as it decodes, a single ``<act>`` or
``<check_price>`` directive at the tail is dispatched to the ordering tools,
and every price the customer hears is composed *after the fact* from the tool
payload (the model is forbidden from speaking money). With
``AGENT_DIRECTIVE_MODE=true`` shipped in ``.env.example`` this path handles
every order by default, so it needs coverage (Josh review item 25).

These tests mock the two external touch-points — ``stream_completion`` (the raw
LLM stream) and ``_execute``/``_execute_price`` (the MCP ordering calls) — so
they run with no network, model, or Docker. The fake stream reproduces the real
one's contract exactly: it feeds the model text to ``on_delta`` character by
character and stops early when the callback raises ``_StopGeneration`` (the
signal that the rest of the generation is unusable), then returns the text it
emitted.
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock

import pytest

from plugins.kiosk import directive_mode


# ── Helpers ───────────────────────────────────────────────────────────────────
def _make_fake_stream(full_text: str):
    """Build a ``stream_completion`` replacement that replays ``full_text``.

    Mirrors the real streamer: deltas are pushed one character at a time, and
    an ``on_delta`` that raises ``_StopGeneration`` ends the stream early (as
    the production ``async with client.stream(...)`` block does), returning
    only the characters emitted so far.
    """

    async def _fake_stream(system_prompt, message, history, on_delta):
        out: list[str] = []
        try:
            for ch in full_text:
                out.append(ch)
                on_delta(ch)
        except directive_mode._StopGeneration:
            pass
        return "".join(out)

    return _fake_stream


def _run_turn(message: str, spoken: list[str], history: list[dict[str, str]] | None = None):
    """Invoke ``run_turn`` with throwaway prompt context, collecting prose."""
    return asyncio.run(
        directive_mode.run_turn(
            message=message,
            user_id="user-1",
            history=history,
            menu_block="Classic Chicken Burger — ₹189",
            base_instruction="You are a kiosk.",
            on_safe_sentence=spoken.append,
        )
    )


def _has_money(sentences: list[str]) -> bool:
    """True if any streamed sentence contains a currency symbol or a digit."""
    return any("₹" in s or any(c.isdigit() for c in s) for s in sentences)


# ── <act> success ─────────────────────────────────────────────────────────────
def test_act_directive_speaks_prose_and_appends_payload_total(monkeypatch):
    monkeypatch.setattr(
        directive_mode,
        "stream_completion",
        _make_fake_stream(
            "Got it, one Classic Chicken Burger added. "
            "<act>add|Classic Chicken Burger|1</act>"
        ),
    )
    execute = AsyncMock(
        return_value=({"total": 189.0, "upsell_suggestions": []}, ["add_to_order"], ["add_to_order"])
    )
    monkeypatch.setattr(directive_mode, "_execute", execute)

    spoken: list[str] = []
    result = _run_turn("add a classic chicken burger", spoken)

    assert result is not None
    assert result["directive"] is True
    assert result["tool_calls"] == ["add_to_order"]
    # The confirmation prose is streamed; the price-bearing tail is only in the
    # final reply, never streamed to TTS.
    assert "Got it, one Classic Chicken Burger added." in spoken
    assert not _has_money(spoken), spoken
    assert "Your total is now ₹189." in result["reply"]
    assert "Would you like anything else?" in result["reply"]
    execute.assert_awaited_once()


def test_act_directive_appends_upsell_offer_from_payload(monkeypatch):
    monkeypatch.setattr(
        directive_mode,
        "stream_completion",
        _make_fake_stream("Added. <act>add|Classic Chicken Burger|1</act>"),
    )
    monkeypatch.setattr(
        directive_mode,
        "_execute",
        AsyncMock(
            return_value=(
                {"total": 189.0, "upsell_suggestions": [{"display": "a cola for ₹49"}]},
                ["add_to_order"],
                ["add_to_order"],
            )
        ),
    )

    spoken: list[str] = []
    result = _run_turn("add a burger", spoken)

    assert result is not None
    assert "Would you also like a cola for ₹49?" in result["reply"]
    # The upsell text carries a price but is composed server-side, so it must
    # not have been streamed as prose.
    assert not _has_money(spoken), spoken


def test_act_directive_returns_cart_payload(monkeypatch):
    # The caller records the cart change in the tool-calling path's session.
    payload = {"total": 169.0, "items": [{"product_name": "Classic Chicken Burger"}]}
    monkeypatch.setattr(
        directive_mode,
        "stream_completion",
        _make_fake_stream("Got it. <act>add|Classic Chicken Burger|1</act>"),
    )
    monkeypatch.setattr(
        directive_mode, "_execute", AsyncMock(return_value=(payload, ["place_order"], ["place_order"]))
    )

    result = _run_turn("add a classic chicken burger", [])

    assert result is not None
    assert result["cart_payload"] == payload


# ── <check_price> ─────────────────────────────────────────────────────────────
def test_check_price_directive_composes_price_from_payload(monkeypatch):
    monkeypatch.setattr(
        directive_mode,
        "stream_completion",
        _make_fake_stream("Let me check. <check_price>Classic Chicken Burger</check_price>"),
    )
    monkeypatch.setattr(
        directive_mode,
        "_execute_price",
        AsyncMock(return_value=({"name": "Classic Chicken Burger", "price": 189.0}, ["get_product"], [])),
    )

    spoken: list[str] = []
    result = _run_turn("how much is the classic chicken burger", spoken)

    assert result is not None
    assert result["directive"] is True
    assert "The Classic Chicken Burger costs ₹189." in result["reply"]
    assert not _has_money(spoken), spoken
    # A price lookup changes nothing in the cart.
    assert result["cart_payload"] is None


# ── Fallback paths (return None) ──────────────────────────────────────────────
def test_no_directive_falls_back_to_tool_path(monkeypatch):
    monkeypatch.setattr(
        directive_mode,
        "stream_completion",
        _make_fake_stream("Sure, what would you like to add?"),
    )
    # _execute must never be reached on the fallback path.
    execute = AsyncMock()
    monkeypatch.setattr(directive_mode, "_execute", execute)

    spoken: list[str] = []
    result = _run_turn("hello", spoken)

    assert result is None
    execute.assert_not_awaited()


def test_unparseable_directive_falls_back(monkeypatch):
    monkeypatch.setattr(
        directive_mode,
        "stream_completion",
        _make_fake_stream("Okay. <act>garbage-no-pipes</act>"),
    )
    monkeypatch.setattr(directive_mode, "_execute", AsyncMock())

    result = _run_turn("do something odd", [])

    assert result is None


def test_model_speaking_money_suppresses_prose_and_falls_back(monkeypatch):
    # If in-context drift makes the model narrate a total itself, directive
    # mode must refuse to speak it and bail to the safe tool-calling path.
    monkeypatch.setattr(
        directive_mode,
        "stream_completion",
        _make_fake_stream("Got it. Your total is now ₹500. <act>add|Classic Chicken Burger|1</act>"),
    )
    monkeypatch.setattr(directive_mode, "_execute", AsyncMock())

    spoken: list[str] = []
    result = _run_turn("add a burger", spoken)

    assert result is None
    assert "Got it." in spoken
    assert not _has_money(spoken), spoken


# ── Committed-then-failed (cannot fall back) ──────────────────────────────────
def test_committed_then_failed_returns_partial_failure_reply(monkeypatch):
    monkeypatch.setattr(
        directive_mode,
        "stream_completion",
        _make_fake_stream("Done. <act>add|Classic Chicken Burger|1</act>"),
    )
    # executed=None signals the action was rejected, but committed is non-empty
    # (an earlier write already landed), so a fallback would double-apply.
    monkeypatch.setattr(
        directive_mode,
        "_execute",
        AsyncMock(return_value=(None, ["add_to_order", "remove_from_order"], ["add_to_order"])),
    )

    result = _run_turn("add then remove", [])

    assert result is not None
    assert result["reply"] == directive_mode._PARTIAL_FAILURE_REPLY
    assert result["directive"] is True
    assert result["tool_calls"] == ["add_to_order", "remove_from_order"]


def test_rejected_action_without_commit_falls_back(monkeypatch):
    monkeypatch.setattr(
        directive_mode,
        "stream_completion",
        _make_fake_stream("Sure. <act>add|Classic Chicken Burger|1</act>"),
    )
    # executed=None and nothing committed → safe to re-run via the tool path.
    monkeypatch.setattr(
        directive_mode,
        "_execute",
        AsyncMock(return_value=(None, ["add_to_order"], [])),
    )

    result = _run_turn("add a burger", [])

    assert result is None


# ── Payload with no total (e.g. a removal that emptied the cart) ──────────────
def test_act_directive_with_no_total_has_empty_tail(monkeypatch):
    monkeypatch.setattr(
        directive_mode,
        "stream_completion",
        _make_fake_stream("Removed. <act>remove|Classic Chicken Burger|1</act>"),
    )
    monkeypatch.setattr(
        directive_mode,
        "_execute",
        AsyncMock(return_value=({"total": None}, ["remove_from_order"], ["remove_from_order"])),
    )

    spoken: list[str] = []
    result = _run_turn("remove the burger", spoken)

    assert result is not None
    # No total in the payload → no price tail appended; the reply is just the
    # scrubbed prose.
    assert "Your total" not in result["reply"]
    assert "Removed." in result["reply"]


# ── Confirmation claim is held until the confirm tool commits ─────────────────
def test_confirmation_claim_held_until_confirm_commits(monkeypatch):
    # Directive mode streams prose before the <act> directive runs, so a
    # "Your order is confirmed." sentence must NOT reach TTS until
    # confirm_active_order has actually committed.
    monkeypatch.setattr(
        directive_mode,
        "stream_completion",
        _make_fake_stream("Got it. Your order is confirmed. <act>confirm</act>"),
    )
    monkeypatch.setattr(
        directive_mode,
        "_execute",
        AsyncMock(return_value=({"total": 189.0}, ["confirm_active_order"], ["confirm_active_order"])),
    )

    spoken: list[str] = []
    result = _run_turn("confirm my order", spoken)

    assert result is not None
    # "Got it." streams immediately; the claim is held, then released only
    # after the commit — so by the end of the turn both have reached TTS.
    assert "Got it." in spoken
    assert "Your order is confirmed." in spoken
    assert spoken.index("Got it.") < spoken.index("Your order is confirmed.")
    assert "Your order is confirmed." in result["reply"]


def test_confirmation_claim_dropped_when_confirm_does_not_commit(monkeypatch):
    # The model hallucinates a confirmation on a turn that did NOT confirm
    # (here the directive is an add, not a confirm). The claim must never be
    # synthesised, and must not appear in the streamed prose or the reply.
    monkeypatch.setattr(
        directive_mode,
        "stream_completion",
        _make_fake_stream(
            "Sure. Your order is confirmed. <act>add|Classic Chicken Burger|1</act>"
        ),
    )
    monkeypatch.setattr(
        directive_mode,
        "_execute",
        AsyncMock(return_value=({"total": 189.0}, ["add_to_order"], ["add_to_order"])),
    )

    spoken: list[str] = []
    result = _run_turn("add a burger", spoken)

    assert result is not None
    assert "Sure." in spoken
    assert "Your order is confirmed." not in spoken
    assert "confirmed" not in result["reply"].lower()


def test_confirmation_claim_not_spoken_when_confirm_fails(monkeypatch):
    # confirm_active_order fails (empty/stale cart): _execute returns
    # executed=None with nothing committed, so the turn falls back to the
    # tool path — and the held claim is dropped, never spoken.
    monkeypatch.setattr(
        directive_mode,
        "stream_completion",
        _make_fake_stream("Got it. Your order is confirmed. <act>confirm</act>"),
    )
    monkeypatch.setattr(
        directive_mode,
        "_execute",
        AsyncMock(return_value=(None, ["confirm_active_order"], [])),
    )

    spoken: list[str] = []
    result = _run_turn("confirm my order", spoken)

    assert result is None
    assert "Got it." in spoken
    assert "Your order is confirmed." not in spoken


def test_failure_claim_copied_from_history_not_spoken_on_fallback(monkeypatch):
    # Observed live: on a repeated "confirm my order" the model copied the
    # previous refusal, which streamed before the turn fell back, so the tool
    # path's refusal was spoken a second time.
    refusal = "Sorry, I couldn't confirm your order just now."
    monkeypatch.setattr(directive_mode, "stream_completion", _make_fake_stream(refusal))

    spoken: list[str] = []
    result = _run_turn("confirm my order", spoken)

    assert result is None
    assert spoken == []


def test_failure_claim_released_after_a_committed_action(monkeypatch):
    monkeypatch.setattr(
        directive_mode,
        "stream_completion",
        _make_fake_stream(
            "Sorry, we're out of shakes. I've added a cola. <act>add|Cola|1</act>"
        ),
    )
    monkeypatch.setattr(
        directive_mode,
        "_execute",
        AsyncMock(return_value=({"total": 30.0}, ["add_to_order"], ["add_to_order"])),
    )

    spoken: list[str] = []
    result = _run_turn("a shake please", spoken)

    assert result is not None
    assert "Sorry, we're out of shakes." in spoken
    assert "Sorry, we're out of shakes." in result["reply"]



def test_farewell_not_spoken_when_confirm_falls_back(monkeypatch):
    monkeypatch.setattr(
        directive_mode,
        "stream_completion",
        _make_fake_stream(
            "Thank you for choosing QuickBite Express! Have a great day! <act>confirm</act>"
        ),
    )
    monkeypatch.setattr(
        directive_mode,
        "_execute",
        AsyncMock(return_value=(None, ["confirm_active_order"], [])),
    )

    spoken: list[str] = []
    result = _run_turn("confirm my order", spoken)

    assert result is None
    assert spoken == []


def test_unrelated_refusal_kept_when_confirm_commits(monkeypatch):
    monkeypatch.setattr(
        directive_mode,
        "stream_completion",
        _make_fake_stream("Sorry, we don't have shakes. <act>confirm</act>"),
    )
    monkeypatch.setattr(
        directive_mode,
        "_execute",
        AsyncMock(return_value=({"total": 169.0}, ["confirm_active_order"], ["confirm_active_order"])),
    )

    spoken: list[str] = []
    result = _run_turn("confirm my order", spoken)

    assert result is not None
    assert "Sorry, we don't have shakes." in spoken


def test_confirm_failure_claim_dropped_when_confirm_commits(monkeypatch):
    monkeypatch.setattr(
        directive_mode,
        "stream_completion",
        _make_fake_stream("Sorry, I couldn't confirm your order. <act>confirm</act>"),
    )
    monkeypatch.setattr(
        directive_mode,
        "_execute",
        AsyncMock(return_value=({"total": 169.0}, ["confirm_active_order"], ["confirm_active_order"])),
    )

    spoken: list[str] = []
    result = _run_turn("confirm my order", spoken)

    assert result is not None
    assert spoken == []
    assert "couldn't" not in result["reply"]


# ── Several items in one turn ─────────────────────────────────────────────────
def test_separate_act_blocks_are_all_executed(monkeypatch):
    # The model often writes one <act> per item even though the prompt asks for
    # one directive with semicolons. Before this was handled, only the first
    # item reached the cart while the spoken reply confirmed both.
    monkeypatch.setattr(
        directive_mode,
        "stream_completion",
        _make_fake_stream(
            "Got it. One burger and two fries."
            "<act>add|Classic Chicken Burger|1</act>"
            "<act>add|Classic French Fries (Regular)|2</act>"
        ),
    )
    execute = AsyncMock(
        return_value=({"total": 367.0, "upsell_suggestions": []}, ["place_order"], ["place_order"])
    )
    monkeypatch.setattr(directive_mode, "_execute", execute)

    spoken: list[str] = []
    result = _run_turn("one chicken burger and two regular fries", spoken)

    assert result is not None
    execute.assert_awaited_once()
    actions = execute.await_args.args[0]
    assert [(a["verb"], a["name"], a["quantity"]) for a in actions] == [
        ("add", "Classic Chicken Burger", 1),
        ("add", "Classic French Fries (Regular)", 2),
    ]
    assert not any("<act>" in s for s in spoken), spoken


def test_semicolon_directive_still_executes_every_clause(monkeypatch):
    monkeypatch.setattr(
        directive_mode,
        "stream_completion",
        _make_fake_stream(
            "Got it. A burger and two fries."
            "<act>add|Classic Chicken Burger|1;add|Classic French Fries (Regular)|2</act>"
        ),
    )
    execute = AsyncMock(
        return_value=({"total": 367.0, "upsell_suggestions": []}, ["place_order"], ["place_order"])
    )
    monkeypatch.setattr(directive_mode, "_execute", execute)

    result = _run_turn("one chicken burger and two regular fries", [])

    assert result is not None
    actions = execute.await_args.args[0]
    assert [a["name"] for a in actions] == ["Classic Chicken Burger", "Classic French Fries (Regular)"]


def test_text_after_the_act_block_stops_collection(monkeypatch):
    monkeypatch.setattr(
        directive_mode,
        "stream_completion",
        _make_fake_stream(
            "Got it. One burger."
            "<act>add|Classic Chicken Burger|1</act>"
            " Anything else? <act>add|Classic French Fries (Regular)|1</act>"
        ),
    )
    execute = AsyncMock(
        return_value=({"total": 189.0, "upsell_suggestions": []}, ["place_order"], ["place_order"])
    )
    monkeypatch.setattr(directive_mode, "_execute", execute)

    spoken: list[str] = []
    result = _run_turn("one chicken burger", spoken)

    assert result is not None
    actions = execute.await_args.args[0]
    assert [a["name"] for a in actions] == ["Classic Chicken Burger"]
    assert "Anything else?" not in " ".join(spoken)


def test_three_separate_act_blocks_are_all_executed(monkeypatch):
    monkeypatch.setattr(
        directive_mode,
        "stream_completion",
        _make_fake_stream(
            "Got it. A burger, fries and a Pepsi."
            "<act>add|Classic Chicken Burger|1</act>\n"
            "<act>add|Classic French Fries (Regular)|1</act> "
            "<act>add|Pepsi (330 ml)|1</act>"
        ),
    )
    execute = AsyncMock(
        return_value=({"total": 317.0, "upsell_suggestions": []}, ["place_order"], ["place_order"])
    )
    monkeypatch.setattr(directive_mode, "_execute", execute)

    result = _run_turn("a chicken burger, regular fries and a pepsi", [])

    assert result is not None
    execute.assert_awaited_once()
    assert [a["name"] for a in execute.await_args.args[0]] == [
        "Classic Chicken Burger", "Classic French Fries (Regular)", "Pepsi (330 ml)",
    ]


def test_multi_item_turn_falls_back_when_an_item_is_rejected(monkeypatch):
    # place_order receives every item at once; if the catalogue resolves none
    # of them, nothing is committed and the whole turn goes to the tool path.
    # (A partial add is committed: see test_partial_add_is_committed below.)
    monkeypatch.setattr(
        directive_mode,
        "stream_completion",
        _make_fake_stream(
            "Got it. A burger and a milkshake."
            "<act>add|Classic Chicken Burger|1</act>"
            "<act>add|Mystery Milkshake|1</act>"
        ),
    )
    execute = AsyncMock(return_value=(None, ["place_order"], []))
    monkeypatch.setattr(directive_mode, "_execute", execute)

    result = _run_turn("a chicken burger and a milkshake", [])

    assert result is None
    assert len(execute.await_args.args[0]) == 2


def test_one_more_adds_one_when_the_model_writes_the_new_total(monkeypatch):
    # With one shake already in the cart, the model wrote the new total (2).
    # place_order adds, so the cart ended with three.
    monkeypatch.setattr(
        directive_mode,
        "stream_completion",
        _make_fake_stream("One more Chocolate Shake added.<act>add|Chocolate Shake|2</act>"),
    )
    execute = AsyncMock(
        return_value=({"total": 9.98, "upsell_suggestions": []}, ["place_order"], ["place_order"])
    )
    monkeypatch.setattr(directive_mode, "_execute", execute)

    spoken: list[str] = []
    result = _run_turn("Add one more Chocolate Shake.", spoken)

    assert result is not None
    actions = execute.await_args.args[0]
    assert [(a["verb"], a["name"], a["quantity"]) for a in actions] == [
        ("add", "Chocolate Shake", 1),
    ]


# ── Re-added items from earlier turns ─────────────────────────────────────────
_BURGER_TURN = [
    {"role": "user", "content": "I'd like a Classic Chicken Burger."},
    {"role": "assistant", "content": "Got it. One Classic Chicken Burger."},
]


def _ok_execute():
    return AsyncMock(
        return_value=({"total": 9.0, "upsell_suggestions": []}, ["place_order"], ["place_order"])
    )


def test_item_from_an_earlier_turn_nobody_named_is_dropped(monkeypatch):
    # Turn 2 asks only for a pizza. Copying the prompt's multi-item example,
    # the model also re-adds the burger from turn 1, so the cart got two.
    monkeypatch.setattr(
        directive_mode,
        "stream_completion",
        _make_fake_stream(
            "Got it. A Margherita Pizza."
            "<act>add|Classic Chicken Burger|1;add|Margherita Pizza|1</act>"
        ),
    )
    execute = _ok_execute()
    monkeypatch.setattr(directive_mode, "_execute", execute)

    result = _run_turn("And a margherita pizza.", [], history=_BURGER_TURN)

    assert result is not None
    actions = execute.await_args.args[0]
    assert [(a["verb"], a["name"], a["quantity"]) for a in actions] == [
        ("add", "Margherita Pizza", 1),
    ]


def test_earlier_item_named_again_this_turn_is_kept(monkeypatch):
    monkeypatch.setattr(
        directive_mode,
        "stream_completion",
        _make_fake_stream(
            "Got it. Another burger and a pizza."
            "<act>add|Classic Chicken Burger|1;add|Margherita Pizza|1</act>"
        ),
    )
    execute = _ok_execute()
    monkeypatch.setattr(directive_mode, "_execute", execute)

    result = _run_turn("Another chicken burger and a margherita pizza.", [], history=_BURGER_TURN)

    assert result is not None
    assert [a["name"] for a in execute.await_args.args[0]] == [
        "Classic Chicken Burger",
        "Margherita Pizza",
    ]


def test_unnamed_item_new_to_the_conversation_is_kept(monkeypatch):
    # "a kids combo" names no word of the menu item, but nothing earlier
    # ordered it, so it is the customer's alias, not a re-add.
    monkeypatch.setattr(
        directive_mode,
        "stream_completion",
        _make_fake_stream(
            "Got it. A Little Ranger Meal and a pizza."
            "<act>add|Little Ranger Meal|1;add|Margherita Pizza|1</act>"
        ),
    )
    execute = _ok_execute()
    monkeypatch.setattr(directive_mode, "_execute", execute)

    result = _run_turn("A kids combo and a margherita pizza.", [], history=_BURGER_TURN)

    assert result is not None
    assert len(execute.await_args.args[0]) == 2


def test_single_item_turn_is_never_filtered(monkeypatch):
    monkeypatch.setattr(
        directive_mode,
        "stream_completion",
        _make_fake_stream("Got it. One more.<act>add|Classic Chicken Burger|1</act>"),
    )
    execute = _ok_execute()
    monkeypatch.setattr(directive_mode, "_execute", execute)

    result = _run_turn("Same again, please.", [], history=_BURGER_TURN)

    assert result is not None
    assert [a["name"] for a in execute.await_args.args[0]] == ["Classic Chicken Burger"]


# ── _execute: partial adds (kiosk-core adds what it can resolve) ─────────────
_PARTIAL = {
    "order_id": 7101,
    "total": 198.0,
    "items": [],
    "just_added": ["Garlic Bread (4 pcs)", "Cold Coffee (300 ml)"],
    "unavailable_items": ["Margarita Pizza (Regular)"],
    "unavailable_message": "'Margarita Pizza (Regular)' is not on the menu. Do not invent them...",
    "available_products": [{"product_id": "PIZZA-VEG-001", "name": "Margherita Pizza (Regular)", "price": 179.0}],
}


def _adds(*names):
    return [{"verb": directive_mode._ADD, "name": n, "quantity": 1} for n in names]


def test_partial_add_is_committed_and_kept(monkeypatch):
    # The resolved items are already in the cart, so the turn must not fall
    # back (the tool path would add them a second time).
    monkeypatch.setattr(directive_mode, "call_tool", AsyncMock(return_value=dict(_PARTIAL)))
    monkeypatch.setattr(directive_mode, "unwrap", lambda r: r)
    payload, called, committed = asyncio.run(directive_mode._execute(
        _adds("Margarita Pizza (Regular)", "Garlic Bread (4 pcs)", "Cold Coffee (300 ml)"), "user-1"))
    assert payload is not None
    assert committed == ["place_order"]


def test_partial_add_that_needs_a_choice_does_not_fall_back(monkeypatch):
    partial = dict(_PARTIAL, needs_choice=True)
    monkeypatch.setattr(directive_mode, "call_tool", AsyncMock(return_value=partial))
    monkeypatch.setattr(directive_mode, "unwrap", lambda r: r)
    payload, _, committed = asyncio.run(directive_mode._execute(_adds("Garlic Bread", "Pizza"), "user-1"))
    assert payload is None
    assert committed == ["place_order"]


def test_nothing_added_still_falls_back(monkeypatch):
    rejected = {"unavailable_items": ["Mystery Milkshake"], "unavailable_message": "x", "just_added": []}
    monkeypatch.setattr(directive_mode, "call_tool", AsyncMock(return_value=rejected))
    monkeypatch.setattr(directive_mode, "unwrap", lambda r: r)
    payload, _, committed = asyncio.run(directive_mode._execute(_adds("Mystery Milkshake"), "user-1"))
    assert payload is None
    assert committed == []


def test_facts_tail_names_the_missing_item_and_offers_the_closest():
    tail = directive_mode._facts_tail(dict(_PARTIAL, upsell_suggestions=[{"display": "Pepsi (330 ml) (59)"}]))
    assert "Sorry, we don't have Margarita Pizza (Regular)." in tail
    assert "198" in tail
    assert tail.endswith("Would you like the Margherita Pizza (Regular) instead?")
    assert "Pepsi" not in tail
