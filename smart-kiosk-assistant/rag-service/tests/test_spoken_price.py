"""Prices are spoken only when the customer asks, or as the order total."""

from __future__ import annotations

import asyncio

import pytest

from plugins.kiosk import category_answer, spoken_price, upsell_accept
from plugins.kiosk.ordering_agent import _browsed_category

C = "₹"


@pytest.mark.parametrize(
    "reply,expected",
    [
        # Upsell offer: the total stays, the offer loses its price.
        ("Got it. A classic chicken burger. Your total is now ₹169. Would you also like Classic French Fries (Regular) (₹89)?",
         "Got it. A classic chicken burger. Your total is now ₹169. Would you also like Classic French Fries (Regular)?"),
        # A category read out with prices (live session, Nov 27th).
        ("We have Chocolate Brownie (₹89) and Vanilla Soft Serve (₹59). Which one would you like to try?",
         "We have Chocolate Brownie and Vanilla Soft Serve. Which one would you like to try?"),
        # Confirmation re-reading the cart.
        ("Your order is confirmed. Order ID: 7283. Total: ₹586. Items: Classic Chicken Burger (₹169), "
         "Vanilla Soft Serve (₹59). Enjoy your meal!",
         "Your order is confirmed. Order ID: 7283. Total: ₹586. Items: Classic Chicken Burger, "
         "Vanilla Soft Serve. Enjoy your meal!"),
        ("Total amount is ₹377. Your items are: Margherita Pizza (Regular) ₹179, Garlic Bread (4 pcs) ₹99.",
         "Total amount is ₹377. Your items are: Margherita Pizza (Regular), Garlic Bread (4 pcs)."),
        ("Double Chicken Tower: ₹219 Onion Rings: ₹109 Total: ₹328",
         "Double Chicken Tower, Onion Rings, Total: ₹328"),
        ("The Margherita Pizza costs ₹179 and the Farmhouse is ₹229.",
         "The Margherita Pizza and the Farmhouse."),
        ("That'll be ₹377 altogether.", "That'll be ₹377 altogether."),
        # Cart lines read back by the model keep the count, lose the price.
        ("Items: Trailblazer Bacon Burger (1 x $6.49), Ranger Nuggets, 10 piece (2 x $4.49). Total: $21.24.",
         "Items: Trailblazer Bacon Burger, Ranger Nuggets, 10 piece, 2 of them. Total: $21.24."),
        # Sizes and pack counts in names are not prices.
        ("I've added Pepsi (330 ml) and Garlic Bread (4 pcs).", "I've added Pepsi (330 ml) and Garlic Bread (4 pcs)."),
    ],
)
def test_item_prices_are_removed_and_the_total_kept(reply, expected):
    assert spoken_price.strip_item_prices(reply, "I'd like a burger.", "$" if "$" in reply else C) == expected


@pytest.mark.parametrize(
    "question",
    ["How much is the Paneer Tikka Burger?", "What does the Kathi Roll cost?", "What's the price of a Mango Lassi?",
     "So, um, how much is the, uh, Chocolate Brownie?", "What are your prices for pizza?"],
)
def test_a_price_question_keeps_every_price(question):
    reply = "The Paneer Tikka Burger is ₹159. Would you also like Onion Rings (₹109)?"
    assert spoken_price.strip_item_prices(reply, question, C) == reply


def test_streamed_sentences_match_the_filtered_reply():
    sentences = ["Got it.", "Your total is now ₹169.", "Would you also like Classic French Fries (Regular) (₹89)?"]
    one_by_one = " ".join(spoken_price.strip_item_prices(s, "", C) for s in sentences)
    assert one_by_one == spoken_price.strip_item_prices(" ".join(sentences), "", C)


def test_filtered_turn_filters_deltas_reply_and_streamed(monkeypatch):
    from agentic import domain_config

    monkeypatch.setattr(domain_config, "get_currency_symbol", lambda: C)
    heard: list[str] = []

    async def run_turn(message, on_safe_sentence=None, **_):
        on_safe_sentence("Would you also like Onion Rings (₹109)?")
        return {"reply": "Would you also like Onion Rings (₹109)?",
                "streamed": "Would you also like Onion Rings (₹109)?"}

    result = asyncio.run(spoken_price.filtered_turn(run_turn, message="Add fries.", on_safe_sentence=heard.append))
    assert heard == ["Would you also like Onion Rings?"]
    assert result["reply"] == result["streamed"] == "Would you also like Onion Rings?"


def test_upsell_acceptance_still_reads_an_offer_without_a_price():
    history = [{"role": "assistant", "content": "Your total is now ₹169. Would you also like Classic French Fries (Regular)?"}]
    assert upsell_accept.offered_item(history) == "Classic French Fries (Regular)"
    history = [{"role": "assistant", "content": "Would you also like Classic French Fries (Regular) (₹89)?"}]
    assert upsell_accept.offered_item(history) == "Classic French Fries (Regular)"


@pytest.mark.parametrize(
    "utterance,expected",
    [
        ("Actually, I think I would like a pizza. What kind of pizzas do you guys have?", ("pizza", False)),
        ("Okay. What desserts do you have?", ("desserts", False)),
        ("I would like a burger. What drinks do you have?", None),
        ("I want a Classic Chicken Burger please. What burgers do you have?", None),
        ("Add fries. What drinks do you have?", None),
    ],
)
def test_last_question_matches_only_after_a_lead_in(utterance, expected):
    assert category_answer.match(utterance) == expected


def test_browsed_category_sets_show_category_for_one_templated_list():
    log = [{"tool_name": "list_products", "kwargs": {"category": "Pizzas"}}]
    assert _browsed_category(log, templated=True) == "pizza"
    assert _browsed_category(log, templated=False) is None
    log.append({"tool_name": "place_order", "kwargs": {}})
    assert _browsed_category(log, templated=True) is None
