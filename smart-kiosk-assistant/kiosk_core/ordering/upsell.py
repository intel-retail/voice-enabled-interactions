"""Rule-based upsell suggestion engine.

Upsell rules are loaded once from ``configs/ordering/upsell_rules.yaml`` at
startup (via :func:`load_upsell_rules`).  The ``UpsellEngine`` is stateless
and thread-safe after initialisation.

Rule YAML format::

    rules:
      - trigger_product_ids: [BURGER-001, BURGER-002]
        suggest_product_ids: [DRINK-001, FRIES-001]
        reason: "Goes great with a burger!"
      - trigger_categories: [pizza]
        suggest_product_ids: [DRINK-001]
        reason: "Customers often pair a drink with pizza."
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import yaml

from kiosk_core.ordering.models import Product, UpsellSuggestion

logger = logging.getLogger(__name__)


@dataclass
class _Rule:
    trigger_product_ids: set[str] = field(default_factory=set)
    trigger_categories: set[str] = field(default_factory=set)
    suggest_product_ids: list[str] = field(default_factory=list)
    reason: str = ""


def _parse_rules(raw: list[dict[str, Any]]) -> list[_Rule]:
    rules: list[_Rule] = []
    for entry in raw:
        rules.append(
            _Rule(
                trigger_product_ids=set(entry.get("trigger_product_ids", [])),
                trigger_categories={c.lower() for c in entry.get("trigger_categories", [])},
                suggest_product_ids=entry.get("suggest_product_ids", []),
                reason=entry.get("reason", "You might also like this."),
            )
        )
    return rules


class UpsellEngine:
    """Suggest complementary products given a list of cart product-ids.

    Args:
        rules_path: Path to ``upsell_rules.yaml``.
    """

    def __init__(self, rules_path: str):
        self._rules: list[_Rule] = []
        self._load(rules_path)

    def _load(self, path: str) -> None:
        try:
            with open(path) as fh:
                data = yaml.safe_load(fh) or {}
            self._rules = _parse_rules(data.get("rules", []))
            logger.info("[UPSELL] Loaded %d upsell rules from %s", len(self._rules), path)
        except FileNotFoundError:
            logger.warning("[UPSELL] Rules file not found at %s — no upsell suggestions will be generated", path)
        except Exception as exc:
            logger.error("[UPSELL] Failed to load rules from %s: %s", path, exc)

    def get_suggestions(
        self,
        cart_product_ids: list[str],
        cart_products: list[Product],
        all_products: dict[str, Product],
    ) -> list[UpsellSuggestion]:
        """Return a deduplicated, ordered list of upsell suggestions.

        Args:
            cart_product_ids: product_id values currently in the cart.
            cart_products:    full Product objects for items in the cart.
            all_products:     lookup dict product_id → Product for the whole catalogue.
        """
        cart_ids = set(cart_product_ids)
        cart_categories = {p.category.lower() for p in cart_products}

        seen_product_ids: set[str] = set()
        suggestions: list[UpsellSuggestion] = []

        for rule in self._rules:
            # Check if any cart item triggers this rule
            triggered = bool(rule.trigger_product_ids & cart_ids) or bool(
                rule.trigger_categories & cart_categories
            )
            if not triggered:
                continue

            for pid in rule.suggest_product_ids:
                if pid in cart_ids or pid in seen_product_ids:
                    continue
                product = all_products.get(pid)
                if not product:
                    logger.debug("[UPSELL] Suggested product_id=%s not found in catalogue", pid)
                    continue
                seen_product_ids.add(pid)
                suggestions.append(UpsellSuggestion(product=product, reason=rule.reason))
                logger.debug("[UPSELL] Suggesting %s (%s): %s", product.name, pid, rule.reason)

        logger.info(
            "[UPSELL] cart=%s → %d suggestion(s)", cart_product_ids, len(suggestions)
        )
        return suggestions


# ---------------------------------------------------------------------------
# How often to offer
# ---------------------------------------------------------------------------
#
# The rules above say WHAT goes with an item. They do not say WHEN to ask.
# Fed the whole cart on every add, they offered something on every order turn:
# a burger in the cart triggered a side offer on every later add, and because
# a rule lists two sides, the offer moved from fries to onion rings once fries
# were in (live session on the Ranger Burgers menu, Nov 27th, 2026: Onion
# Rings were offered after the fries, the nuggets and the cobbler).
#
# A cashier asks once. ``UpsellLedger`` holds that rule per order:
#
# * only the items added in this call trigger an offer, not the whole cart;
# * a kind (the suggested item's category) the cart already holds is skipped;
# * a kind offered earlier on this order is never offered again. If the
#   customer wanted it they took it then; if not, that was a decline;
# * at most ``max_per_order`` offers per order (default 1).


class UpsellLedger:
    """Remembers, per order, which kinds of item were already offered.

    In memory only: a kiosk-core restart forgets it, which at worst allows one
    more offer on an order that was open across the restart.

    Args:
        max_per_order: Offers allowed on one order. 0 turns offers off.
    """

    def __init__(self, max_per_order: int = 1):
        self.max_per_order = max_per_order
        self._offered: dict[int, list[str]] = {}

    def pick(
        self,
        order_id: int | None,
        suggestions: list[UpsellSuggestion],
        cart_product_ids: list[str],
        cart_categories: set[str],
        record: bool = True,
    ) -> list[UpsellSuggestion]:
        """Return at most one suggestion the customer has not been offered yet.

        Args:
            order_id: The order the offer is for. ``None`` is never recorded.
            suggestions: Engine output for the items just added, in rule order.
            cart_product_ids: Every product in the order after the add.
            cart_categories: Lower-cased categories of those products.
            record: False for a dry run. A speculative preview and its real
                replay must pick the same offer, so a preview writes nothing.

        Returns:
            A list of zero or one suggestion.
        """
        offered = self._offered.get(order_id, []) if order_id is not None else []
        if len(offered) >= self.max_per_order:
            return []
        cart = set(cart_product_ids)
        for s in suggestions:
            kind = (s.product.category or "").lower()
            if s.product.product_id in cart or kind in cart_categories or kind in offered:
                continue
            if record and order_id is not None:
                self._offered.setdefault(order_id, []).append(kind)
            return [s]
        return []

    def offer(
        self,
        engine: "UpsellEngine",
        all_products: dict[str, Product],
        order_id: int | None,
        added_product_ids: list[str],
        cart_product_ids: list[str],
        record: bool = True,
    ) -> list[UpsellSuggestion]:
        """Run the rules on the items just added, then ``pick`` one offer.

        Args:
            engine: The loaded rules.
            all_products: product_id to Product for the whole catalogue.
            order_id: The order the items went into.
            added_product_ids: Products this call added.
            cart_product_ids: Every product in the order after the add.
            record: False for a dry run.
        """
        added = [all_products[pid] for pid in added_product_ids if pid in all_products]
        suggestions = engine.get_suggestions(added_product_ids, added, all_products)
        cart_categories = {
            all_products[pid].category.lower() for pid in cart_product_ids if pid in all_products
        }
        return self.pick(order_id, suggestions, cart_product_ids, cart_categories, record=record)

    def forget(self, order_id: int | None) -> None:
        """Drop an order once it is confirmed or cancelled."""
        self._offered.pop(order_id, None)
