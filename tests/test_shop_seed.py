"""Checks for the VoltMarkt seed: counts, determinism and internal consistency."""

import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

SEED_SCRIPT = Path(__file__).resolve().parents[1] / "data" / "shop" / "seed_shop.py"
TABLES = ["shop_meta", "products", "customers", "orders", "order_items", "invoices", "returns"]


def build(out_dir: Path, seed: int = 42) -> Path:
    subprocess.run([sys.executable, str(SEED_SCRIPT), "--out-dir", str(out_dir), "--seed", str(seed)],
                   check=True, capture_output=True)
    return out_dir / "voltmarkt.db"


def dump(db: Path) -> dict:
    with sqlite3.connect(db) as conn:
        return {t: conn.execute(f"SELECT * FROM {t} ORDER BY 1, 2").fetchall() for t in TABLES}


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = build(tmp_path_factory.mktemp("shop"))
    conn = sqlite3.connect(path)
    yield conn
    conn.close()


def q(conn, sql, *args):
    return conn.execute(sql, args).fetchall()


def test_counts(db):
    assert q(db, "SELECT COUNT(*) FROM customers")[0][0] == 200
    assert q(db, "SELECT COUNT(*) FROM orders")[0][0] == 500
    assert q(db, "SELECT COUNT(*) FROM products")[0][0] == 20
    assert q(db, "SELECT COUNT(*) FROM tickets")[0][0] == 0


def test_same_seed_same_data(tmp_path):
    assert dump(build(tmp_path / "a")) == dump(build(tmp_path / "b"))
    a = sorted((tmp_path / "a" / "products").glob("*.md"))
    b = sorted((tmp_path / "b" / "products").glob("*.md"))
    assert [p.read_bytes() for p in a] == [p.read_bytes() for p in b]


def test_other_seed_other_data(tmp_path):
    assert dump(build(tmp_path / "a", 42))["orders"] != dump(build(tmp_path / "b", 7))["orders"]


def test_order_10482_exists(db):
    assert q(db, "SELECT COUNT(*) FROM orders WHERE order_id = 10482")[0][0] == 1


def test_order_totals_add_up(db):
    bad = q(db, """
        SELECT o.order_id FROM orders o
        JOIN (SELECT order_id, SUM(quantity * unit_price_cents) s FROM order_items GROUP BY 1) i
          USING (order_id)
        WHERE o.subtotal_cents != i.s OR o.total_cents != o.subtotal_cents + o.shipping_cents
    """)
    assert bad == []


def test_free_shipping_rule(db):
    assert q(db, "SELECT COUNT(*) FROM orders WHERE subtotal_cents >= 5000 AND shipping_cents != 0")[0][0] == 0
    assert q(db, "SELECT COUNT(*) FROM orders WHERE subtotal_cents < 5000 AND shipping_cents != 495")[0][0] == 0


def test_invoices_match_orders(db):
    assert q(db, """SELECT COUNT(*) FROM invoices i JOIN orders o USING (order_id)
                    WHERE i.gross_cents != o.total_cents OR i.net_cents + i.vat_cents != i.gross_cents""")[0][0] == 0
    # every shipped order has an invoice, no unshipped order has one
    assert q(db, """SELECT COUNT(*) FROM orders o LEFT JOIN invoices i USING (order_id)
                    WHERE (o.shipped_at IS NULL) != (i.invoice_number IS NULL)""")[0][0] == 0


def test_status_timeline_is_consistent(db):
    assert q(db, "SELECT COUNT(*) FROM orders WHERE status = 'delivered' AND delivered_at IS NULL")[0][0] == 0
    assert q(db, "SELECT COUNT(*) FROM orders WHERE status IN ('shipped','delayed') AND tracking_number IS NULL")[0][0] == 0
    assert q(db, "SELECT COUNT(*) FROM orders WHERE delivered_at < shipped_at OR shipped_at < order_date")[0][0] == 0
    ref = q(db, "SELECT value FROM shop_meta WHERE key = 'reference_date'")[0][0]
    assert q(db, "SELECT COUNT(*) FROM orders WHERE order_date > ? || 'T23:59:59'", ref)[0][0] == 0


def test_every_status_needed_by_the_intents_occurs(db):
    statuses = {r[0] for r in q(db, "SELECT DISTINCT status FROM orders")}
    assert {"processing", "shipped", "delayed", "delivered", "cancelled", "return_requested", "returned"} <= statuses
    assert {r[0] for r in q(db, "SELECT DISTINCT status FROM returns")} >= {"requested", "refunded", "rejected"}
    assert q(db, "SELECT COUNT(*) FROM orders WHERE payment_status = 'overdue'")[0][0] > 0


def test_products_have_pages_and_usb_c_mix(db, tmp_path_factory):
    usb = {r[0] for r in q(db, "SELECT has_usb_c FROM products")}
    assert usb == {0, 1}  # needed for "is it USB-C compatible?" questions with both answers
    shop_dir = Path(q(db, "PRAGMA database_list")[0][2]).parent
    for (doc,) in q(db, "SELECT doc_path FROM products"):
        assert (shop_dir / doc).is_file(), doc


def test_contact_data_is_fictional(db):
    domains = {r[0].split("@")[1] for r in q(db, "SELECT email FROM customers")}
    assert all(d.endswith(".example") or d.split(".")[0] == "example" for d in domains)
    phones = [r[0] for r in q(db, "SELECT phone FROM customers WHERE phone IS NOT NULL")]
    assert all(p.startswith("+49 30 23125") for p in phones)
