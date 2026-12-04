"""Speak a price only when the customer asks for one, or as the order total.

The kiosk has a screen that shows every price. Reading prices aloud on every
turn made replies long and slow: a category browse read each item with its
price, every upsell offer carried one, and the confirmation re-read the whole
cart with prices. Customers asked for one rule (Nov 27th, 2026 live session):

* a direct price question ("how much is the brownie?") gets the price;
* otherwise the only amount spoken is the order total.

``strip_item_prices`` applies that rule to finished text. It runs at the
rag-service endpoint on every streamed sentence and on the final reply, so it
covers the templates, directive mode and free LLM narration alike. It works
sentence by sentence (an amount is judged only by the text before it in the
same sentence), so filtering the streamed sentences one by one gives the same
text as filtering the joined reply, and the caller's "streamed is a prefix of
the reply" check still holds.
"""

from __future__ import annotations

import os
import re

ENABLED = os.getenv("KIOSK_SPOKEN_PRICES_ONLY_WHEN_ASKED", "true").lower() not in ("false", "0", "no")

# A direct price question. Broader than reply_templates.is_price_query_intent,
# which only routes single-item lookups to the cached catalogue: here a miss
# would hide a price the customer asked for, so lean toward keeping prices.
_ASKS_PRICE_RE = re.compile(
    r"\bhow\s+much\b|\bprices?\b|\bcosts?\b|\bpriced\b|\bhow\s+expensive\b|\bcheap(?:er|est)?\b|"
    r"\bexpensive\b|\brupees?\b|\bdollars?\b|\bbudget\b",
    re.IGNORECASE,
)

# Words that mark an amount as the order total.
_TOTAL_RE = re.compile(
    r"\btotal\b|\bcomes?\s+to\b|\baltogether\b|\bamount\s+due\b|\bin\s+all\b|\bthat(?:'ll|\s+will)\s+be\b",
    re.IGNORECASE,
)

_SENTENCE_END_RE = re.compile(r"[.!?](?=\s|$)")


def asks_for_price(utterance: str) -> bool:
    """True when the customer's message asks about a price or cost."""
    return bool(_ASKS_PRICE_RE.search(utterance or ""))


def _amount_re(currency: str) -> re.Pattern[str]:
    cur = re.escape(currency)
    amount = cur + r"\s?\d[\d,]*(?:\.\d+)?(?:\s*each)?"
    return re.compile(
        # "(₹89)" after a name
        r"\s*\(\s*" + amount + r"\s*\)"
        # ": ₹219", "- ₹219", ", ₹219", "for ₹89", "at ₹89", "costs ₹89", or a bare "₹219"
        r"|\s*(?:[:\-–—]\s*|,\s*|\b(?:for|at|costs?|priced\s+at|is|are)\s+)?" + amount
    )


def strip_item_prices(text: str, utterance: str = "", currency: str | None = None) -> str:
    """Remove every spoken amount that is not the order total.

    Args:
        text: A reply, or one streamed sentence of it.
        utterance: The customer's message this turn. A price question keeps
            every amount.
        currency: Currency symbol; defaults to the configured one.

    Returns:
        ``text`` with per-item prices removed and spacing tidied.
    """
    if not ENABLED or not text or asks_for_price(utterance):
        return text
    if currency is None:
        from agentic import domain_config

        currency = domain_config.get_currency_symbol()
    if not currency or currency not in text:
        return text
    # "Ranger Fries, Medium (1 x $2.49)" is a cart line: keep the count, drop
    # the price. Removing only the amount left "(1 x)" (live session, Nov 27th).
    cur = re.escape(currency)
    text = re.sub(
        r"\s*\(\s*(\d+)\s*[x\u00d7]\s*" + cur + r"\s?\d[\d,]*(?:\.\d+)?\s*\)",
        lambda m: "" if m.group(1) == "1" else f", {m.group(1)} of them",
        text,
    )

    out: list[str] = []
    last = 0
    for m in _amount_re(currency).finditer(text):
        before = text[last:m.start()]
        # Only the current sentence counts: text after the last sentence end.
        ctx_start = 0
        for end in _SENTENCE_END_RE.finditer(before):
            ctx_start = end.end()
        if _TOTAL_RE.search(before[ctx_start:]):
            out.append(text[last:m.end()])
        else:
            out.append(before)
            # "Tower: ₹219 Onion Rings: ₹109" lists items with no separator
            # but the price. Keep them apart with a comma.
            if re.match(r"\s+[A-Z]", text[m.end():]) and not re.search(r"[,.;:!?]\s*$", before):
                out.append(",")
        last = m.end()
    out.append(text[last:])
    cleaned = "".join(out)
    # Tidy what removal leaves behind: "Items: A, B." stays readable,
    # "like Fries ?" loses the space, doubled spaces collapse.
    cleaned = re.sub(r"\s+([?.!,;:])", r"\1", cleaned)
    cleaned = re.sub(r",\s*,", ",", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip() if text.strip() == text else cleaned


async def filtered_turn(run_turn, *, message: str, on_safe_sentence=None, **kwargs):
    """Run one agent turn with prices filtered from everything it speaks.

    Args:
        run_turn: The agent's unfiltered ``chat`` coroutine function.
        message: The customer's message this turn.
        on_safe_sentence: Streaming callback, or None.
        **kwargs: Passed through to ``run_turn``.

    Returns:
        The turn result with ``reply`` and ``streamed`` filtered the same way
        as the sentences already handed to ``on_safe_sentence``.
    """
    callback = None
    if on_safe_sentence is not None:
        def callback(sentence: str) -> None:
            on_safe_sentence(strip_item_prices(sentence, message))

    result = await run_turn(message=message, on_safe_sentence=callback, **kwargs)
    if isinstance(result, dict):
        for key in ("reply", "streamed"):
            if isinstance(result.get(key), str) and result[key]:
                result[key] = strip_item_prices(result[key], message)
    return result
