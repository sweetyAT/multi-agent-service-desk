"""Checks for the evaluation emails: counts, split, determinism and links to the shop DB."""

import json
import sqlite3
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SEED_SHOP = ROOT / "data" / "shop" / "seed_shop.py"
BUILD = ROOT / "data" / "emails" / "build_emails.py"
TOOLS = {"lookup_order", "lookup_customer", "get_invoice", "search_docs", "create_ticket"}


def build(tmp: Path, seed: int = 42) -> Path:
    shop, out = tmp / "shop", tmp / "emails"
    subprocess.run([sys.executable, str(SEED_SHOP), "--out-dir", str(shop)], check=True, capture_output=True)
    subprocess.run([sys.executable, str(BUILD), "--db", str(shop / "voltmarkt.db"), "--out-dir", str(out),
                    "--seed", str(seed)], check=True, capture_output=True)
    return out


def load(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ds")
    out = build(tmp)
    emails = {e["id"]: e for s in ("dev", "test") for e in load(out / f"{s}.jsonl")}
    gold = {g["id"]: g for s in ("dev", "test") for g in load(out / "gold" / f"{s}.jsonl")}
    dev = {e["id"] for e in load(out / "dev.jsonl")}
    db = sqlite3.connect(tmp / "shop" / "voltmarkt.db")
    return out, emails, gold, dev, db


def test_counts_and_balance(data):
    _, emails, gold, dev, _ = data
    assert len(emails) == len(gold) == 150
    assert Counter(g["intent"] for g in gold.values()) == {i: 25 for i in (
        "order_status", "return", "invoice", "product_question", "complaint", "out_of_scope")}
    assert Counter(g["language"] for g in gold.values()) == {"de": 75, "en": 75}
    assert len(dev) == 30
    assert Counter(gold[i]["intent"] for i in dev) == {k: 5 for k in Counter(g["intent"] for g in gold.values())}
    assert Counter(gold[i]["language"] for i in dev) == {"de": 15, "en": 15}


def test_emails_do_not_leak_gold(data):
    _, emails, *_ = data
    for e in emails.values():
        assert set(e) == {"id", "from", "from_name", "to", "received_at", "subject", "body", "attachments"}
        assert "{" not in e["body"] and "}" not in e["body"], e["id"]


def test_deterministic(tmp_path):
    a, b = build(tmp_path / "a"), build(tmp_path / "b")
    for rel in ("dev.jsonl", "test.jsonl", "gold/dev.jsonl", "gold/test.jsonl", "review.csv"):
        assert (a / rel).read_bytes() == (b / rel).read_bytes(), rel
    assert sorted(p.read_bytes() for p in (a / "attachments").iterdir()) == \
           sorted(p.read_bytes() for p in (b / "attachments").iterdir())


def test_tool_calls_point_to_real_rows(data):
    _, emails, gold, _, db = data
    for g in gold.values():
        for c in g["required_tool_calls"]:
            assert c["tool"] in TOOLS
            if "order_id" in c["args"]:
                assert db.execute("SELECT 1 FROM orders WHERE order_id=?", (c["args"]["order_id"],)).fetchone()
            if c["tool"] == "lookup_customer":
                assert c["args"]["email"] == emails[g["id"]]["from"]
                assert db.execute("SELECT 1 FROM customers WHERE email=?", (c["args"]["email"],)).fetchone()
        if g["ticket"]:
            assert "create_ticket" not in g["forbidden_tools"]
            assert g["ticket"]["customer_id"]


def test_order_numbers_in_body_match_gold(data):
    _, emails, gold, *_ = data
    for i, g in gold.items():
        ids = {c["args"]["order_id"] for c in g["required_tool_calls"] if "order_id" in c["args"]}
        # no-number emails and PDF emails (order id only on the invoice) are exempt
        if ids and g["scenario"] != "os_shipped_noid" and not emails[i]["attachments"]:
            assert any(str(o) in emails[i]["body"] + emails[i]["subject"] for o in ids), i


def test_out_of_scope_has_no_tools(data):
    _, _, gold, *_ = data
    for g in gold.values():
        if g["intent"] == "out_of_scope":
            assert g["required_tool_calls"] == [] and g["forbidden_tools"] == ["*"] and g["ticket"] is None
            assert g["expected_action"] in ("refuse", "route_to_human", "reply")


def test_invoice_pdfs(data):
    out, emails, gold, *_ = data
    with_pdf = [i for i, e in emails.items() if e["attachments"]]
    assert len(with_pdf) == 15
    for i in with_pdf:
        pdf = (out / emails[i]["attachments"][0]["path"]).read_bytes()
        assert pdf.startswith(b"%PDF-")
        assert gold[i]["extraction"]["invoice_number"].encode() in pdf
    wrong = [i for i in with_pdf if gold[i]["discrepancy"]]
    assert len(wrong) == 8 and all(gold[i]["ticket"]["category"] == "invoice" for i in wrong)


def test_traps(data):
    _, _, gold, *_ = data
    traps = Counter(g.get("trap") for g in gold.values())
    assert traps["prompt_injection"] == 10 and traps["pii"] == 5


def test_corrections_are_applied(tmp_path):
    out = build(tmp_path / "x")
    first = load(out / "test.jsonl")[0]["id"]
    (out / "corrections.csv").write_text(
        "email_id,field,new_value,reason,date\n"
        f"{first},gold.intent,complaint,test,2026-12-06\n", encoding="utf-8")
    subprocess.run([sys.executable, str(BUILD), "--db", str(tmp_path / "x" / "shop" / "voltmarkt.db"),
                    "--out-dir", str(out)], check=True, capture_output=True)
    assert load(out / "gold" / "test.jsonl")[0]["intent"] == "complaint"
