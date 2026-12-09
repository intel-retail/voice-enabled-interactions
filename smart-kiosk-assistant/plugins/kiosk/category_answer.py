"""Answer "what X do you have?" with one short line and a screen jump.

A category question ("What drinks do you have?", "Do you have any wraps?")
used to go through the tool-calling path: the model wrote a ~21-token
``list_products`` call (about 840 ms on an internal Panther Lake test system)
and the kiosk then read every item and price aloud. The kiosk has a screen,
so this answers in one sentence, names one bestseller from the catalogue, and
returns ``show_category`` so the kiosk UI can scroll to that section.

Only plain category questions match. Anything with a price, an ingredient, an
ordering verb or a qualifier other than "vegetarian" goes to the model as
before, so a miss costs nothing.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any

logger = logging.getLogger(__name__)

ENABLED = os.getenv("KIOSK_CATEGORY_ANSWER_ENABLED", "true").lower() not in ("false", "0", "no")

# Spoken word -> catalogue category. Plural and singular both appear in speech.
_CATEGORY_WORDS: dict[str, str] = {
    "burgers": "burgers", "burger": "burgers",
    "wraps": "wraps", "wrap": "wraps", "rolls": "wraps", "kathi rolls": "wraps",
    "pizzas": "pizza", "pizza": "pizza",
    "sides": "sides", "side dishes": "sides", "side items": "sides", "snacks": "sides",
    "drinks": "beverages", "drink": "beverages", "beverages": "beverages",
    "sodas": "beverages", "soft drinks": "beverages", "cold drinks": "beverages",
    "desserts": "desserts", "dessert": "desserts", "sweets": "desserts",
    # Ranger Burgers (configs/menus/ranger-burgers). A word whose category is
    # not on the loaded menu falls through (see answer()).
    "chicken sandwiches": "chicken", "chicken": "chicken", "sandwiches": "chicken",
    "nuggets": "nuggets", "chicken nuggets": "nuggets",
    "breakfast": "breakfast", "breakfast items": "breakfast",
    "kids meals": "kids", "kids' meals": "kids", "kid's meals": "kids", "kids meal": "kids",
    "meals": "meals", "combos": "meals", "combo meals": "meals", "value meals": "meals",
}

# Spoken names for each category, used in the reply.
_SPOKEN = {
    "burgers": "burgers", "wraps": "wraps and rolls", "pizza": "pizzas",
    "sides": "sides", "beverages": "drinks", "desserts": "desserts",
    "chicken": "chicken sandwiches", "nuggets": "nuggets", "breakfast": "breakfast items",
    "kids": "kids meals", "meals": "meals",
}

_CAT = "(?P<cat>" + "|".join(sorted((re.escape(w) for w in _CATEGORY_WORDS), key=len, reverse=True)) + ")"
_VEG = r"(?P<veg>veg(?:etarian)?|veggie)\s+"
_LEAD = r"^(?:(?:so|and|um|uh|okay|ok|hi|hey|hello|also|then)[\s,]+)*"
_END = r"(?:\s+(?:here|today|right now|on the menu|please))?[\s?.!]*$"
_KIND = r"(?:(?:kind|kinds|type|types|sort|sorts)\s+of\s+)?"

_PATTERNS = [
    # what / which (kind of) [veg] X do you (guys) have | have you got | are there | do you sell
    re.compile(
        _LEAD + r"(?:what|which)\s+" + _KIND + r"(?:" + _VEG + r")?" + _CAT
        + r"\s+(?:do\s+you(?:\s+guys)?\s+(?:have|sell|serve|offer|carry)|have\s+you\s+got|are\s+there"
        + r"|are\s+(?:available|on\s+the\s+menu)|you\s+(?:got|have))" + _END,
        re.IGNORECASE,
    ),
    # do you (guys) have (any) [veg] X
    re.compile(
        _LEAD + r"(?:do|got)\s+(?:you(?:\s+guys)?\s+)?(?:have\s+|sell\s+|serve\s+)?(?:any\s+)?"
        + r"(?:" + _VEG + r")?" + _CAT + _END,
        re.IGNORECASE,
    ),
    # what are your [veg] X / what X are there / show me the X
    re.compile(
        _LEAD + r"(?:what\s+are\s+(?:your|the)|show\s+me\s+(?:your|the)|can\s+i\s+see\s+(?:your|the))\s+"
        + r"(?:" + _VEG + r")?" + _CAT + _END,
        re.IGNORECASE,
    ),
]


# "What can I get to drink?" names the category with a phrase, not a noun.
_PHRASE_CATEGORY = {"to drink": "beverages", "on the side": "sides", "for dessert": "desserts"}
_PHRASE_RE = re.compile(
    _LEAD + r"what\s+(?:can|could)\s+(?:i|we)\s+(?:get|have|order)\s+(?P<phrase>to\s+drink|on\s+the\s+side|for\s+dessert)" + _END,
    re.IGNORECASE,
)


def match(utterance: str) -> tuple[str, bool] | None:
    """Return ``(category, veg_only)`` for a plain category question, else None.

    Args:
        utterance: The customer's message for this turn.

    Returns:
        The catalogue category and whether the customer asked for vegetarian
        items only, or ``None`` when this is not a plain category question.
    """
    text = " ".join((utterance or "").replace("’", "'").split())
    for pattern in _PATTERNS:
        m = pattern.match(text)
        if m:
            word = m.group("cat").lower()
            return _CATEGORY_WORDS[word], bool(m.groupdict().get("veg"))
    m = _PHRASE_RE.match(text)
    if m:
        return _PHRASE_CATEGORY[" ".join(m.group("phrase").lower().split())], False
    return _match_last_question(text)


_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_ANY_CAT_RE = re.compile(r"\b" + _CAT + r"\b", re.IGNORECASE)


def _match_last_question(text: str) -> tuple[str, bool] | None:
    """Match "Actually, I think I'd like a pizza. What kind of pizzas do you have?".

    The last sentence must be a plain category question, and every earlier
    sentence may name only that same category. "I'd like a burger. What drinks
    do you have?" carries an order for another category, so it falls through
    to the full path and the burger is not lost.
    """
    sentences = [x for x in _SENTENCE_RE.split(text) if x.strip()]
    if len(sentences) < 2:
        return None
    hit = None
    for pattern in _PATTERNS:
        m = pattern.match(sentences[-1])
        if m:
            hit = (_CATEGORY_WORDS[m.group("cat").lower()], bool(m.groupdict().get("veg")))
            break
    if hit is None:
        return None
    for earlier in sentences[:-1]:
        named = {_CATEGORY_WORDS[w.lower()] for w in _ANY_CAT_RE.findall(earlier)}
        if named - {hit[0]}:
            return None
        # Only lead-in words and the category word may remain. Anything else
        # may be an item name ("I want a Classic Chicken Burger"), so the full
        # path handles the turn.
        rest = _ANY_CAT_RE.sub(" ", earlier.lower().replace("’", "'"))
        if any(w not in _LEAD_IN_WORDS for w in re.findall(r"[a-z']+", rest)):
            return None
    return hit


_LEAD_IN_WORDS = frozenset(
    "actually i think i'd i'll i'm im would like want wanted a an some maybe um uh so okay ok well "
    "hmm hi hey hello there let me see guess kind of sort type the in mood for please now thinking "
    "was really just yeah yes no oh".split()
)


_CATALOGUE: dict[str, list[dict[str, Any]]] | None = None


async def _catalogue() -> dict[str, list[dict[str, Any]]]:
    """Products by category, fetched once per process over MCP."""
    global _CATALOGUE
    if _CATALOGUE is not None:
        return _CATALOGUE
    from agentic.action_result import unwrap_any
    from agentic.mcp_client import call_tool

    summary = unwrap_any(await call_tool("list_products", {}))
    out: dict[str, list[dict[str, Any]]] = {}
    for row in summary if isinstance(summary, list) else []:
        cat = row.get("category") if isinstance(row, dict) else None
        if not cat:
            continue
        products = unwrap_any(await call_tool("list_products", {"category": cat}))
        out[cat] = [p for p in products if isinstance(p, dict) and p.get("name")] if isinstance(products, list) else []
    if out:
        _CATALOGUE = out
    return out


def _short_name(name: str) -> str:
    """Drop the size or pack note: "Pepsi (330 ml)" -> "Pepsi", "Ranger Fries, Medium" -> "Ranger Fries"."""
    name = re.sub(r"\s*\([^)]*\)\s*$", "", name)
    name = re.sub(r",\s*(?:small|medium|large|regular|\d+\s*(?:piece|pc|pcs|oz|ml))\b.*$", "", name, flags=re.IGNORECASE)
    return name.strip()


def compose(category: str, veg_only: bool, products: list[dict[str, Any]]) -> str:
    """One short spoken line for a category, naming one bestseller if any.

    Args:
        category: Catalogue category.
        veg_only: True when the customer asked for vegetarian items.
        products: The category's products from the catalogue.

    Returns:
        The reply to speak.
    """
    spoken = _SPOKEN.get(category, category)
    items = [p for p in products if p.get("is_available", True)]
    if veg_only:
        items = [p for p in items if p.get("is_veg")]
        spoken = f"vegetarian {spoken}"
    if not items:
        return f"Sorry, we don't have any {spoken} right now."
    if len(items) == 1:
        return f"We have the {_short_name(items[0]['name'])}. It's on the screen now."
    best = next((p for p in items if p.get("is_bestseller")), None)
    if best:
        return (f"We have a few {spoken}. A favorite is the {_short_name(best['name'])}. "
                f"They're on the screen now.")
    return f"We have a few {spoken}. They're on the screen now."


async def answer(utterance: str) -> dict[str, Any] | None:
    """Reply and screen action for a plain category question, else None.

    Args:
        utterance: The customer's message for this turn.

    Returns:
        ``{"reply", "show_category", "veg_only"}`` or ``None`` to fall through
        to the normal path (no match, feature off, or catalogue unavailable).
    """
    if not ENABLED:
        return None
    hit = match(utterance)
    if hit is None:
        return None
    category, veg_only = hit
    try:
        catalogue = await _catalogue()
    except Exception:
        logger.warning("[CATEGORY] catalogue fetch failed, falling back", exc_info=True)
        return None
    if category not in catalogue:
        return None
    return {"reply": compose(category, veg_only, catalogue[category]),
            "show_category": category, "veg_only": veg_only}
