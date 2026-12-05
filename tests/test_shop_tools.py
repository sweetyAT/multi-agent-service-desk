"""Tests for the shop tools (src/tools/shop.py) and the MCP server (src/tools/server.py).

Each test module builds its own database from the seed script, so the tests never touch
data/shop/voltmarkt.db. The gold-label tests check the tool contract the evaluation
depends on: every tool call and ticket in data/emails/gold/ must work as written.
"""

import importlib.util
import json
import sqlite3
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

from src.tools.shop import ShopDB, ShopError

ROOT = Path(__file__).resolve().parents[1]
SEED_SCRIPT = ROOT / "data" / "shop" / "seed_shop.py"
DOCS_DIR = ROOT / "data" / "shop"
GOLD_FILES = [ROOT / "data" / "emails" / "gold" / f for f in ("dev.jsonl", "test.jsonl")]
FIXED_NOW = datetime(2026, 12, 1, 10, 30, 0)


@pytest.fixture(scope="module")
def seed_db(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("shop")
    subprocess.run([sys.executable, str(SEED_SCRIPT), "--out-dir", str(out), "--seed", "42"],
                   check=True, capture_output=True)
    return out / "voltmarkt.db"


@pytest.fixture()
def shop(seed_db, tmp_path) -> ShopDB:
    """A fresh copy per test, so tickets written in one test never show up in another."""
    db = ShopDB.fresh_copy(seed_db, tmp_path / "voltmarkt.db")
    return ShopDB(db, docs_dir=DOCS_DIR, clock=lambda: FIXED_NOW)


def one(shop, sql, *args):
    with sqlite3.connect(shop.db_path) as conn:
        return conn.execute(sql, args).fetchone()


def ticket_count(shop) -> int:
    return one(shop, "SELECT COUNT(*) FROM tickets")[0]


# --------------------------------------------------------------------------- lookup_order

def test_lookup_order_matches_database(shop):
    order = shop.lookup_order(10482)
    row = one(shop, "SELECT customer_id, status, total_cents, carrier, tracking_number FROM orders "
                    "WHERE order_id = 10482")
    assert (order.customer_id, order.status, order.total_cents, order.carrier, order.tracking_number) == row
    assert order.total_eur == round(order.total_cents / 100, 2)
    assert sum(i.line_total_cents for i in order.items) == order.subtotal_cents
    assert order.items[0].product_name


def test_lookup_order_unknown(shop):
    with pytest.raises(ShopError, match="No order with number 99999"):
        shop.lookup_order(99999)


def test_delayed_orders_are_flagged_overdue(shop):
    (oid,) = one(shop, "SELECT order_id FROM orders WHERE status = 'delayed' LIMIT 1")
    assert shop.lookup_order(oid).delivery_overdue is True
    (oid,) = one(shop, "SELECT order_id FROM orders WHERE status = 'delivered' LIMIT 1")
    assert shop.lookup_order(oid).delivery_overdue is False


def test_lookup_order_includes_returns(shop):
    (oid,) = one(shop, "SELECT order_id FROM returns LIMIT 1")
    assert shop.lookup_order(oid).returns[0].rma_number.startswith(f"RMA-{oid}-")


# ------------------------------------------------------------------------ lookup_customer

def test_lookup_customer_by_email_ignores_case_and_spaces(shop):
    cid, email = one(shop, "SELECT customer_id, email FROM customers LIMIT 1")
    cust = shop.lookup_customer(f"  {email.upper()} ")
    assert cust.customer_id == cid
    n = one(shop, "SELECT COUNT(*) FROM orders WHERE customer_id = ?", cid)[0]
    assert len(cust.orders) == n


def test_lookup_customer_unknown(shop):
    with pytest.raises(ShopError, match="No customer"):
        shop.lookup_customer("nobody@example.com")
    with pytest.raises(ShopError):
        shop.lookup_customer("")


# ---------------------------------------------------------------------------- get_invoice

def test_get_invoice_amounts(shop):
    inv = shop.get_invoice(10482)
    assert inv.invoice_number.startswith("RE-2026-")
    assert inv.net_cents + inv.vat_cents == inv.gross_cents == shop.lookup_order(10482).total_cents
    assert inv.gross_eur == round(inv.gross_cents / 100, 2)
    assert inv.customer_name


def test_get_invoice_before_shipping(shop):
    (oid,) = one(shop, "SELECT order_id FROM orders WHERE status = 'processing' LIMIT 1")
    with pytest.raises(ShopError, match="no invoice yet"):
        shop.get_invoice(oid)


# ---------------------------------------------------------------------------- search_docs

@pytest.mark.parametrize("query, source", [
    ("Ist das Ladegerät PowerCube mit USB-C kompatibel?", "products/VM-1001"),
    ("Does the Voltix Classic charger have USB-C?", "products/VM-1002"),
    ("Can I return opened in-ear headphones? hygiene seal", "policies/rueckgabe-widerruf.md"),
    ("How long is the warranty on the Tessin SSD?", "products/VM-1017"),
    ("Wie lange dauert der Versand?", "policies/versand-lieferung.md"),
])
def test_search_docs_finds_the_right_document(shop, query, source):
    hits = shop.search_docs(query).hits
    assert any(h.source.startswith(source) for h in hits), [h.source for h in hits]


def test_search_docs_result_shape(shop):
    res = shop.search_docs("Rückgabe 30 Tage", top_k=2)
    assert len(res.hits) == 2
    assert res.hits[0].score >= res.hits[1].score
    assert res.hits[0].text and res.hits[0].doc_type in ("product", "policy")
    assert shop.search_docs("*").hits == []


# -------------------------------------------------------------------------- create_ticket

def test_create_ticket_writes_row_and_fills_customer(shop):
    t = shop.create_ticket("complaint", "high", "Paket beschädigt", "Display gesprungen.",
                           order_id=10482, language="de")
    owner = one(shop, "SELECT customer_id FROM orders WHERE order_id = 10482")[0]
    assert t.customer_id == owner and t.status == "open"
    assert t.created_at == "2026-12-01T10:30:00"
    assert shop.list_tickets() == [t]


def test_create_ticket_without_order(shop):
    (cid,) = one(shop, "SELECT customer_id FROM customers LIMIT 1")
    t = shop.create_ticket("other", "low", "Feedback", "Customer praised the service.", customer_id=cid)
    assert t.order_id is None and t.customer_id == cid


@pytest.mark.parametrize("kwargs, msg", [
    (dict(category="spam"), "category"),
    (dict(priority="critical"), "priority"),
    (dict(subject=""), "subject"),
    (dict(order_id=99999), "No order"),
    (dict(customer_id="KD-999999"), "No customer"),
    (dict(customer_id="bob"), "customer_id"),
    (dict(language="fr"), "language"),
])
def test_create_ticket_rejects_bad_input_and_writes_nothing(shop, kwargs, msg):
    args = dict(category="return", priority="normal", subject="Rückgabe", description="Kunde möchte zurückgeben.")
    args.update(kwargs)
    with pytest.raises(ShopError, match=msg):
        shop.create_ticket(**args)
    assert ticket_count(shop) == 0


def test_create_ticket_rejects_order_of_another_customer(shop):
    owner = one(shop, "SELECT customer_id FROM orders WHERE order_id = 10482")[0]
    (other,) = one(shop, "SELECT customer_id FROM customers WHERE customer_id != ? LIMIT 1", owner)
    with pytest.raises(ShopError, match="does not belong"):
        shop.create_ticket("return", "normal", "Rückgabe", "x" * 10, order_id=10482, customer_id=other)
    assert ticket_count(shop) == 0


# ------------------------------------------------------------------- gold-label contract

def gold_labels():
    rows = []
    for f in GOLD_FILES:
        if f.is_file():
            rows += [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows


GOLD = gold_labels()
needs_gold = pytest.mark.skipif(not GOLD, reason="data/emails/gold not built")


@needs_gold
def test_gold_uses_only_our_tools():
    names = {"lookup_order", "lookup_customer", "get_invoice", "search_docs", "create_ticket"}
    used = {c["tool"] for g in GOLD for c in g["required_tool_calls"]}
    used |= {t for g in GOLD for t in g["forbidden_tools"] if t != "*"}
    assert used <= names, used - names


@needs_gold
def test_every_gold_tool_call_succeeds(shop):
    calls = {(c["tool"], json.dumps(c["args"], sort_keys=True)) for g in GOLD for c in g["required_tool_calls"]}
    for tool, args in sorted(calls):
        result = getattr(shop, tool)(**json.loads(args))
        assert result is not None, (tool, args)


@needs_gold
def test_every_gold_ticket_can_be_created(shop):
    for g in GOLD:
        t = g["ticket"]
        if not t:
            continue
        made = shop.create_ticket(t["category"], t["priority"], f"Gold {g['id']}", "Created by test.",
                                  order_id=t.get("order_id"), customer_id=t.get("customer_id"))
        assert (made.category, made.priority, made.order_id, made.customer_id) == \
               (t["category"], t["priority"], t.get("order_id"), t["customer_id"]), g["id"]
        if t.get("order_id"):  # the customer is filled from the order when the agent leaves it out
            again = shop.create_ticket(t["category"], t["priority"], "x" * 5, "x" * 5, order_id=t["order_id"])
            assert again.customer_id == t["customer_id"], g["id"]


# ------------------------------------------------------------------------- MCP server

needs_mcp = pytest.mark.skipif(importlib.util.find_spec("mcp") is None, reason="mcp not installed")


def run_client(shop, fn):
    import anyio
    from mcp.client import Client

    from src.tools.server import build_server

    async def main():
        async with Client(build_server(shop)) as client:
            return await fn(client)

    return anyio.run(main)


@needs_mcp
def test_server_exposes_exactly_the_five_tools_with_gold_arguments(shop):
    from src.tools.server import TOOL_NAMES

    async def go(c):
        return {t.name: t.input_schema for t in (await c.list_tools()).tools}

    tools = run_client(shop, go)
    assert tuple(tools) == TOOL_NAMES
    assert tools["lookup_order"]["required"] == ["order_id"]
    assert tools["lookup_customer"]["required"] == ["email"]
    assert tools["get_invoice"]["required"] == ["order_id"]
    assert tools["search_docs"]["required"] == ["query"]
    assert {"category", "priority", "order_id", "customer_id"} <= set(tools["create_ticket"]["properties"])


@needs_mcp
def test_server_call_returns_structured_result(shop):
    async def go(c):
        return await c.call_tool("lookup_order", {"order_id": 10482})

    res = run_client(shop, go)
    assert not res.is_error
    assert res.structured_content["order_id"] == 10482
    assert "total_eur" in res.structured_content


@needs_mcp
def test_server_reports_expected_errors_to_the_model(shop):
    async def go(c):
        return await c.call_tool("get_invoice", {"order_id": 99999})

    res = run_client(shop, go)
    assert res.is_error
    assert "No order with number 99999" in res.content[0].text


@needs_mcp
def test_server_create_ticket_writes(shop):
    async def go(c):
        return await c.call_tool("create_ticket", {
            "category": "invoice", "priority": "normal", "subject": "Falscher Betrag",
            "description": "Rechnung zeigt falsche Versandkosten.", "order_id": 10482})

    res = run_client(shop, go)
    assert not res.is_error and res.structured_content["ticket_id"] == 1
    assert ticket_count(shop) == 1
