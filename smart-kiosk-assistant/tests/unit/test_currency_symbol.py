"""Tests for the menu's currency symbol in kiosk-core.

kiosk-core writes some prices itself (the upsell offer "Fountain Drink, Medium
($1.79)"). It reads the symbol from the menu's products.yaml. rag-service reads
the same symbol from the menu's reply_templates.yaml, so the two must agree in
every menu pack.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from kiosk_core import config as kiosk_config
from kiosk_core.config import _load_currency_symbol
from kiosk_core.ordering import mcp_server

_APP_DIR = Path(__file__).resolve().parents[2]


def _menu_dirs() -> list[Path]:
    """The default menu (./configs) and every pack under ./configs/menus."""
    menus = _APP_DIR / "configs" / "menus"
    return [_APP_DIR / "configs"] + sorted(p for p in menus.iterdir() if p.is_dir())


def test_symbol_is_read_from_products_yaml(tmp_path: Path) -> None:
    path = tmp_path / "products.yaml"
    path.write_text('currency_symbol: "$"\nproducts: []\n', encoding="utf-8")
    assert _load_currency_symbol(str(path)) == "$"


def test_missing_key_keeps_rupee(tmp_path: Path) -> None:
    path = tmp_path / "products.yaml"
    path.write_text("products: []\n", encoding="utf-8")
    assert _load_currency_symbol(str(path)) == "₹"


def test_missing_file_keeps_rupee(tmp_path: Path) -> None:
    assert _load_currency_symbol(str(tmp_path / "absent.yaml")) == "₹"


@pytest.mark.parametrize("menu_dir", _menu_dirs(), ids=lambda p: p.name)
def test_menu_pack_symbols_agree(menu_dir: Path) -> None:
    """kiosk-core and rag-service must put the same symbol on a price."""
    products = yaml.safe_load((menu_dir / "ordering" / "products.yaml").read_text(encoding="utf-8"))
    templates = yaml.safe_load(
        (menu_dir / "rag-service" / "reply_templates.yaml").read_text(encoding="utf-8")
    )
    assert products.get("currency_symbol") == templates.get("currency_symbol")


def test_upsell_display_uses_menu_symbol(monkeypatch) -> None:
    suggestion = SimpleNamespace(
        model_dump=lambda: {"product": {"name": "Fountain Drink, Medium", "price": 1.79}}
    )

    async def fake_suggestions(*_a, **_k):
        return [suggestion]

    monkeypatch.setattr(kiosk_config, "CURRENCY_SYMBOL", "$")
    monkeypatch.setattr(
        mcp_server, "_svc", lambda: SimpleNamespace(offer_for_added=fake_suggestions)
    )

    result = asyncio.run(mcp_server._attach_upsell({"items": [{"product_id": "BURGER-001"}]}, ["BURGER-001"]))

    assert result["upsell_suggestions"][0]["display"] == "Fountain Drink, Medium ($1.79)"


def test_upsell_display_keeps_two_decimals(monkeypatch) -> None:
    suggestion = SimpleNamespace(
        model_dump=lambda: {"product": {"name": "Ranger Fries, Medium", "price": 2.5}}
    )

    async def fake_suggestions(*_a, **_k):
        return [suggestion]

    monkeypatch.setattr(kiosk_config, "CURRENCY_SYMBOL", "$")
    monkeypatch.setattr(
        mcp_server, "_svc", lambda: SimpleNamespace(offer_for_added=fake_suggestions)
    )

    result = asyncio.run(mcp_server._attach_upsell({"items": [{"product_id": "BURGER-001"}]}, ["BURGER-001"]))

    assert result["upsell_suggestions"][0]["display"] == "Ranger Fries, Medium ($2.50)"


def test_menu_currency_endpoint(monkeypatch) -> None:
    """The UI reads the symbol here, so the screen matches what the kiosk says."""
    from kiosk_core.ordering import api

    monkeypatch.setattr(kiosk_config, "CURRENCY_SYMBOL", "$")
    assert asyncio.run(api.menu_currency()) == {"currency_symbol": "$"}
