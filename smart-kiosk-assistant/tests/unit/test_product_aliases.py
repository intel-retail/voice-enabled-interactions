"""Tests for spoken product aliases from products.yaml.

A product may list ``aliases`` ("medium soda" for "Fountain Drink, Medium").
kiosk-core resolves an exact alias to that product. Aliases never take part in
the substring, token or difflib steps, and a menu without aliases resolves
exactly as before.
"""

from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path

import pytest
import yaml

from kiosk_core.ordering import service
from kiosk_core.ordering.models import Product
from kiosk_core.ordering.service import _resolve_against, load_aliases

_APP_DIR = Path(__file__).resolve().parents[2]
_RANGER = _APP_DIR / "configs" / "menus" / "ranger-burgers" / "ordering" / "products.yaml"
_QUICKBITE = _APP_DIR / "configs" / "ordering" / "products.yaml"


def _products(path: Path) -> list[Product]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [
        Product(
            product_id=e["product_id"], name=e["name"], category=e["category"],
            price=float(e["price"]), is_veg=bool(e.get("is_veg", True)),
        )
        for e in data["products"]
    ]


@pytest.fixture(scope="module")
def ranger() -> tuple[list[Product], dict[str, set[str]]]:
    return _products(_RANGER), load_aliases(str(_RANGER))


def _name(result) -> str | None:
    return result.product.name if result.status == "MATCH" else None


def test_every_ranger_alias_resolves_to_its_own_product(ranger) -> None:
    products, aliases = ranger
    by_id = {p.product_id: p.name for p in products}
    data = yaml.safe_load(_RANGER.read_text(encoding="utf-8"))
    for entry in data["products"]:
        for alias in entry.get("aliases", []):
            result = _resolve_against(alias, products, aliases)
            assert _name(result) == by_id[entry["product_id"]], alias


@pytest.mark.parametrize(
    ("ref", "expected"),
    [
        ("medium soda", "Fountain Drink, Medium"),
        ("a medium soda", "Fountain Drink, Medium"),
        ("medium sodas", "Fountain Drink, Medium"),
        ("ten piece nuggets", "Ranger Nuggets, 10 piece"),
        ("fries", "Ranger Fries, Medium"),
    ],
)
def test_spoken_alias_forms(ranger, ref: str, expected: str) -> None:
    products, aliases = ranger
    assert _name(_resolve_against(ref, products, aliases)) == expected


def test_alias_does_not_pull_a_different_size(ranger) -> None:
    """"fries" is the medium's alias; "large fries" must still be the large."""
    products, aliases = ranger
    assert _name(_resolve_against("large fries", products, aliases)) == "Ranger Fries, Large"


def test_name_wins_over_alias() -> None:
    products = [
        Product(product_id="A", name="Shake", category="desserts", price=3.0),
        Product(product_id="B", name="Vanilla Shake", category="desserts", price=3.0),
    ]
    aliases = {"shake": {"B"}}
    assert _name(_resolve_against("shake", products, aliases)) == "Shake"


def test_shared_alias_is_ambiguous() -> None:
    products = [
        Product(product_id="A", name="Cola, Small", category="beverages", price=1.0),
        Product(product_id="B", name="Cola, Large", category="beverages", price=2.0),
    ]
    result = _resolve_against("soda", products, {"soda": {"A", "B"}})
    assert result.status == "AMBIGUOUS"
    assert {p.product_id for p in result.candidates} == {"A", "B"}


def test_alias_is_exact_only(ranger) -> None:
    """A longer reference that merely contains an alias is not an alias match."""
    products, aliases = ranger
    without = _resolve_against("medium soda with no ice", products, {})
    with_aliases = _resolve_against("medium soda with no ice", products, aliases)
    assert with_aliases.status == without.status
    assert _name(with_aliases) == _name(without)


def test_menu_without_aliases_resolves_as_before() -> None:
    products = _products(_QUICKBITE)
    aliases = load_aliases(str(_QUICKBITE))
    assert aliases == {}
    for ref in ["classic chicken burger", "peri peri fries", "pepsi", "brownie", "sushi"]:
        assert _resolve_against(ref, products, aliases) == _resolve_against(ref, products)


def test_missing_file_gives_no_aliases(tmp_path: Path) -> None:
    assert load_aliases(str(tmp_path / "absent.yaml")) == {}


def test_cart_removal_resolves_alias(monkeypatch, ranger) -> None:
    products, _ = ranger
    soda = next(p for p in products if p.name == "Fountain Drink, Medium")
    burger = next(p for p in products if p.name == "Ranger Classic Burger")

    class _Repo:
        def __init__(self, _db) -> None:
            pass

        async def list_all(self):
            return products

    @contextlib.asynccontextmanager
    async def _db():
        yield None

    monkeypatch.setattr(service, "get_db", _db)
    monkeypatch.setattr(service, "SqliteProductRepository", _Repo)
    monkeypatch.setattr(service.config, "PRODUCTS_YAML_PATH", str(_RANGER))
    svc = service.OrderingService.__new__(service.OrderingService)

    found = asyncio.run(svc.resolve_cart_item("the medium soda", [soda.product_id, burger.product_id]))

    assert found == soda.product_id
