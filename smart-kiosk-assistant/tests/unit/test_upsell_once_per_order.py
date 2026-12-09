"""One upsell offer per order, never the same kind twice (Ranger Burgers menu).

Replays the order sequence from the live session on Nov 27th, 2026. Before the
fix, kiosk-core fed the whole cart to the rules on every add, so Onion Rings
were offered after the fries, the nuggets and the cobbler.
"""

from pathlib import Path

import yaml

from kiosk_core.ordering.models import Product
from kiosk_core.ordering.upsell import UpsellEngine, UpsellLedger

MENU = Path(__file__).resolve().parents[2] / "configs" / "menus" / "ranger-burgers" / "ordering"


def _catalogue() -> dict[str, Product]:
    data = yaml.safe_load((MENU / "products.yaml").read_text())
    rows = data["products"] if isinstance(data, dict) else data
    return {
        r["product_id"]: Product(product_id=r["product_id"], name=r["name"],
                                 category=r["category"], price=r["price"])
        for r in rows
    }


PRODUCTS = _catalogue()
ENGINE = UpsellEngine(str(MENU / "upsell_rules.yaml"))
BY_NAME = {p.name: pid for pid, p in PRODUCTS.items()}


class _Order:
    """Runs adds through the ledger the way place_order/update_order do."""

    def __init__(self, ledger: UpsellLedger, order_id: int):
        self.ledger, self.order_id, self.cart = ledger, order_id, []

    def add(self, *names: str, record: bool = True) -> list[str]:
        added = [BY_NAME[n] for n in names]
        cart = self.cart + added
        if record:
            self.cart = cart
        offers = self.ledger.offer(ENGINE, PRODUCTS, self.order_id, added, cart, record=record)
        return [o.product.name for o in offers]


def test_live_session_gets_one_offer_per_order():
    ledger = UpsellLedger(max_per_order=1)
    first = _Order(ledger, 4)
    assert first.add("Ranger Classic Burger") == ["Ranger Fries, Medium"]
    assert first.add("Ranger Fries, Medium") == []  # accepted; no onion rings next
    ledger.forget(4)  # confirmed

    second = _Order(ledger, 5)
    assert second.add("Trailblazer Bacon Burger") == ["Ranger Fries, Medium"]
    assert second.add("Ranger Fries, Medium") == []
    assert second.add("Ranger Nuggets, 10 piece", "Fountain Drink, Medium") == []
    assert second.add("Peach Cobbler Hand Pie") == []


def test_only_items_just_added_trigger_an_offer():
    # A burger already in the cart must not trigger a side offer when a
    # dessert is added. Room for two offers, so only the trigger rule decides.
    ledger = UpsellLedger(max_per_order=2)
    order = _Order(ledger, 7)
    order.add("Ranger Classic Burger")
    # Fed the whole cart, the burger rules come first and offer a drink.
    # Fed only the pie, the dessert rule offers a coffee.
    assert order.add("Peach Cobbler Hand Pie") == ["Coffee, Medium"]


def test_a_kind_is_never_offered_twice_on_one_order():
    ledger = UpsellLedger(max_per_order=5)
    order = _Order(ledger, 8)
    assert order.add("Ranger Classic Burger") == ["Ranger Fries, Medium"]
    # Declined (nothing taken). Another burger must not offer a side again,
    # neither fries nor onion rings.
    again = order.add("Trailblazer Bacon Burger")
    assert all(PRODUCTS[BY_NAME[n]].category != "sides" for n in again)


def test_dry_run_records_nothing():
    ledger = UpsellLedger(max_per_order=1)
    order = _Order(ledger, 9)
    preview = order.add("Ranger Classic Burger", record=False)
    real = order.add("Ranger Classic Burger")
    assert preview == real == ["Ranger Fries, Medium"]


def test_zero_turns_offers_off():
    assert _Order(UpsellLedger(max_per_order=0), 10).add("Ranger Classic Burger") == []
