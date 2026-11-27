"""Tests for answering plain category questions with one line and a screen jump."""

from __future__ import annotations

import asyncio

import pytest

from plugins.kiosk import category_answer


@pytest.mark.parametrize(
    "utterance,expected",
    [
        ("What drinks do you have?", ("beverages", False)),
        ("Which pizzas do you have?", ("pizza", False)),
        ("What desserts do you have?", ("desserts", False)),
        ("Um, what sides do you guys have?", ("sides", False)),
        ("Do you have any wraps?", ("wraps", False)),
        ("Do you have any vegetarian burgers?", ("burgers", True)),
        ("What veg burgers do you have?", ("burgers", True)),
        ("Which burgers are on the menu?", ("burgers", False)),
        ("What can I get to drink?", ("beverages", False)),
        ("Show me the desserts.", ("desserts", False)),
    ],
)
def test_plain_category_questions_match(utterance, expected):
    assert category_answer.match(utterance) == expected


@pytest.mark.parametrize(
    "utterance",
    [
        "Can I get a Pepsi?",
        "I want two burgers.",
        "I'd like one Classic Chicken Burger please.",
        "What comes on the Spicy Chicken Crunch Burger?",
        "How much is the Chocolate Brownie?",
        "Do you have spicy burgers?",
        "Which burger is the best?",
        "Do you have burgers and fries?",
        "What do you recommend?",
        "Do you have any milkshakes?",
    ],
)
def test_everything_else_falls_through(utterance):
    assert category_answer.match(utterance) is None


_BURGERS = [
    {"name": "Crispy Veg Patty Burger", "is_veg": True, "is_bestseller": True},
    {"name": "Paneer Tikka Burger", "is_veg": True, "is_bestseller": True},
    {"name": "Classic Chicken Burger", "is_veg": False, "is_bestseller": True},
    {"name": "Double Chicken Tower", "is_veg": False, "is_bestseller": False},
]


def test_reply_is_one_short_line_with_a_bestseller():
    reply = category_answer.compose("burgers", False, _BURGERS)
    assert reply == "We have a few burgers. A favorite is the Crispy Veg Patty Burger. They're on the screen now."
    assert "₹" not in reply


def test_vegetarian_question_names_only_vegetarian_items():
    reply = category_answer.compose("burgers", True, _BURGERS)
    assert "vegetarian burgers" in reply
    assert "Chicken" not in reply


def test_one_item_category_names_it():
    reply = category_answer.compose("beverages", False, [{"name": "Pepsi (330 ml)"}])
    assert reply == "We have the Pepsi. It's on the screen now."


def test_answer_returns_show_category(monkeypatch):
    async def fake_catalogue():
        return {"burgers": _BURGERS}

    monkeypatch.setattr(category_answer, "_catalogue", fake_catalogue)
    monkeypatch.setattr(category_answer, "ENABLED", True)
    hit = asyncio.run(category_answer.answer("Do you have any vegetarian burgers?"))
    assert hit["show_category"] == "burgers"
    assert hit["veg_only"] is True


def test_answer_falls_through_when_disabled(monkeypatch):
    monkeypatch.setattr(category_answer, "ENABLED", False)
    assert asyncio.run(category_answer.answer("What drinks do you have?")) is None


@pytest.mark.parametrize(
    "utterance,expected",
    [
        ("What kind of chicken sandwiches do you have?", ("chicken", False)),
        ("Do you have any breakfast?", ("breakfast", False)),
        ("What kids meals do you have?", ("kids", False)),
        ("What combos do you have?", ("meals", False)),
        ("What nuggets do you have?", ("nuggets", False)),
    ],
)
def test_ranger_burgers_categories_match(utterance, expected):
    assert category_answer.match(utterance) == expected


def test_size_after_a_comma_is_dropped_from_the_favorite():
    reply = category_answer.compose("sides", False, [
        {"name": "Ranger Fries, Medium", "is_bestseller": True}, {"name": "Ranger Onion Rings"}])
    assert reply == "We have a few sides. A favorite is the Ranger Fries. They're on the screen now."
