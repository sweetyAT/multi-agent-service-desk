"""Shop backend for the VoltMarkt tools: plain Python over the SQLite seed database.

This module has no MCP dependency, so agents, the baseline and the tests can call it
directly. ``src/tools/server.py`` exposes the same five functions as an MCP server.

Rules that matter for the evaluation:
  * The five tools and their arguments match the gold labels in data/emails/gold/
    exactly: lookup_order(order_id), lookup_customer(email), get_invoice(order_id),
    search_docs(query), create_ticket(category, priority, ..., order_id, customer_id).
  * "Today" is the shop's reference date (``shop_meta.reference_date``), never the
    real clock, so results do not change from one day to the next.
  * Expected failures (unknown order, invalid ticket, ...) raise ``ShopError`` with
    a message written for the model to read. Nothing is written in that case.
  * Only ``create_ticket`` writes. Point each evaluation run at a fresh copy of the
    database (``ShopDB.fresh_copy``) so runs cannot leak into each other.
  * ``search_docs`` is a keyword stand-in over the Markdown docs. The Qdrant +
    reranking retriever replaces its body later; the signature stays.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Iterator, Optional

from pydantic import ValidationError

from src.schemas import (
    CreateTicketInput,
    Customer,
    DocHit,
    DocSearchResult,
    Invoice,
    Order,
    OrderItem,
    OrderSummary,
    ReturnRecord,
    Ticket,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = REPO_ROOT / "data" / "shop" / "voltmarkt.db"
DB_ENV_VAR = "VOLTMARKT_DB"


class ShopError(Exception):
    """An expected failure. The message is shown to the model."""


# --------------------------------------------------------------------------- #
# Normalisation helpers
# --------------------------------------------------------------------------- #

_FOLD = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"})


def fold(text: str) -> str:
    """Lower-case and spell out umlauts, so 'Ladegerät' matches 'ladegeraet'."""
    return text.lower().translate(_FOLD)


def normalize_customer_id(customer_id: str) -> str:
    s = customer_id.strip().upper().replace(" ", "")
    if re.fullmatch(r"\d{6}", s):
        s = f"KD-{s}"
    elif re.fullmatch(r"KD\d{6}", s):
        s = f"KD-{s[2:]}"
    return s


# --------------------------------------------------------------------------- #
# Document search (keyword stand-in for the later RAG retriever)
# --------------------------------------------------------------------------- #

# English words mapped to the German terms in the docs, so an English question
# still finds the German page. The real retriever will use multilingual embeddings.
SYNONYMS = {
    "headphones": ["kopfhoerer"], "headphone": ["kopfhoerer"], "headset": ["kopfhoerer"],
    "earbuds": ["in-ear", "ohrhoerer"], "earphones": ["in-ear", "ohrhoerer"],
    "charger": ["ladegeraet", "netzteil"], "charge": ["laden", "ladegeraet"], "charging": ["laden"],
    "cable": ["kabel"], "battery": ["akku", "powerbank"], "speaker": ["lautsprecher"],
    "screen": ["monitor", "display"], "keyboard": ["tastatur"], "mouse": ["maus"],
    "camera": ["webcam", "kamera"], "watch": ["smartwatch", "uhr"], "phone": ["phone", "smartphone"],
    "handy": ["phone", "smartphone"], "drive": ["ssd"], "memory": ["speicher", "microsd"],
    "card": ["microsd", "karte"], "lamp": ["lampe"], "bulb": ["lampe"], "light": ["lampe", "led"],
    "ereader": ["e-book"], "e-reader": ["e-book"], "kindle": ["e-book"], "dock": ["hub"],
    "compatible": ["kompatib"], "compatibility": ["kompatib"], "kompatibel": ["kompatib"],
    "warranty": ["garantie", "gewaehrleistung"], "guarantee": ["garantie"],
    "return": ["rueckgabe", "ruecksendung"], "returns": ["rueckgabe"], "refund": ["erstattung"],
    "shipping": ["versand"], "delivery": ["lieferung"], "deliver": ["lieferung"],
    "delayed": ["verzoegerung"], "late": ["verzoegerung"], "damaged": ["beschaedigt", "transportschaden"],
    "broken": ["defekt", "beschaedigt"], "defective": ["defekt"], "invoice": ["rechnung"],
    "payment": ["zahlung"], "pay": ["zahlung", "bezahlen"], "vat": ["mwst"], "price": ["preis"],
    "box": ["lieferumfang"], "included": ["lieferumfang", "enthalten"], "waterproof": ["wasser", "ip"],
    "hygiene": ["hygiene"], "seal": ["versiegelung"], "reset": ["werkseinstellungen"],
    "complaint": ["beschwerde"], "contact": ["kontakt"], "hours": ["servicezeiten", "erreichbar"],
}
STOPWORDS = {
    "the", "a", "an", "and", "or", "for", "with", "is", "it", "my", "of", "to", "do", "does", "you",
    "have", "has", "can", "i", "me", "this", "that", "be", "in", "on", "at", "what", "how", "which",
    "der", "die", "das", "den", "dem", "und", "oder", "fuer", "mit", "ist", "ein", "eine", "einen",
    "mein", "meine", "haben", "hat", "sie", "ihr", "ich", "gibt", "es", "kann", "wie", "was",
    "zu", "von", "auf", "im", "an", "auch", "nicht", "bei",
}


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[\w\-]+", fold(text)) if t not in STOPWORDS and len(t) > 1]


def _load_chunks(shop_dir: Path) -> list[dict]:
    """Split every product page and policy into '## ' sections, each tagged with its doc title."""
    chunks = []
    for sub in ("products", "policies"):
        for path in sorted((shop_dir / sub).glob("*.md")):
            text = path.read_text(encoding="utf-8")
            meta = {}
            if text.startswith("---"):
                _, fm, text = text.split("---", 2)
                for line in fm.strip().splitlines():
                    k, _, v = line.partition(":")
                    meta[k.strip()] = v.strip().strip('"')
            title_m = re.search(r"^# (.+)$", text, re.M)
            title = meta.get("title") or meta.get("name") or (title_m.group(1) if title_m else path.stem)
            parts = re.split(r"^## ", text, flags=re.M)
            intro, sections = parts[0], parts[1:]
            intro = re.sub(r"^# .+$", "", intro, flags=re.M).strip()
            if intro:
                sections.insert(0, "Überblick\n" + intro)
            for sec in sections:
                heading, _, body = sec.partition("\n")
                body = body.strip()
                if not body:
                    continue
                chunks.append({
                    "source": f"{sub}/{path.name}", "doc_type": "product" if sub == "products" else "policy",
                    "sku": meta.get("sku"), "title": title, "section": heading.strip(), "text": body,
                    "_hay": fold(f"{meta.get('sku', '')} {title} {heading} {body}"),
                })
    return chunks


# --------------------------------------------------------------------------- #
# Shop database
# --------------------------------------------------------------------------- #

class ShopDB:
    """The five shop tools. One short-lived SQLite connection per call (safe across threads)."""

    def __init__(self, db_path: str | os.PathLike | None = None,
                 docs_dir: str | os.PathLike | None = None,
                 clock: Optional[Callable[[], datetime]] = None):
        self.db_path = Path(db_path or os.environ.get(DB_ENV_VAR) or DEFAULT_DB)
        if not self.db_path.is_file():
            raise FileNotFoundError(
                f"Shop database not found at {self.db_path}. Build it with: python data/shop/seed_shop.py")
        with self._conn() as conn:
            meta = dict(conn.execute("SELECT key, value FROM shop_meta").fetchall())
        self.today = date.fromisoformat(meta["reference_date"])
        self.docs_dir = Path(docs_dir) if docs_dir else DEFAULT_DB.parent
        self._chunks: Optional[list[dict]] = None
        self._clock = clock

    @staticmethod
    def fresh_copy(source: str | os.PathLike, target: str | os.PathLike) -> Path:
        """Copy the seed database to ``target`` (one per evaluation run) and return the path."""
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        return target

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            with conn:  # commits on success, rolls back on error
                yield conn
        finally:
            conn.close()

    def _now(self) -> str:
        """Timestamp for new rows: the shop's 'today' with the current wall-clock time."""
        if self._clock is not None:
            return self._clock().isoformat(timespec="seconds")
        return datetime.combine(self.today, datetime.now().time()).isoformat(timespec="seconds")

    def _order_row(self, conn, order_id: int) -> sqlite3.Row:
        row = conn.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone()
        if row is None:
            raise ShopError(f"No order with number {order_id} exists.")
        return row

    def _items(self, conn, order_id: int) -> list[OrderItem]:
        rows = conn.execute("""
            SELECT i.line_no, i.sku, p.name AS product_name, i.quantity, i.unit_price_cents
            FROM order_items i JOIN products p USING (sku)
            WHERE i.order_id = ? ORDER BY i.line_no""", (order_id,)).fetchall()
        return [OrderItem(**dict(r)) for r in rows]

    # ------------------------------------------------------------------ tools

    def lookup_order(self, order_id: int) -> Order:
        with self._conn() as conn:
            o = dict(self._order_row(conn, order_id))
            inv = conn.execute("SELECT invoice_number FROM invoices WHERE order_id = ?",
                               (order_id,)).fetchone()
            items = self._items(conn, order_id)
            returns = [ReturnRecord(**dict(r)) for r in conn.execute(
                "SELECT * FROM returns WHERE order_id = ? ORDER BY rma_number", (order_id,))]
        overdue = (o["status"] in ("processing", "shipped", "delayed")
                   and o["expected_delivery"] is not None
                   and date.fromisoformat(o["expected_delivery"]) < self.today)
        address = f'{o.pop("ship_street")}, {o.pop("ship_postal_code")} {o.pop("ship_city")}'
        return Order(**o, delivery_overdue=overdue, shipping_address=address,
                     invoice_number=inv["invoice_number"] if inv else None,
                     items=items, returns=returns)

    def lookup_customer(self, email: str) -> Customer:
        key = (email or "").strip().lower()
        if not key:
            raise ShopError("Give the customer's e-mail address.")
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM customers WHERE lower(email) = ?", (key,)).fetchone()
            if row is None:
                raise ShopError(f"No customer with e-mail address {email.strip()} exists.")
            orders = conn.execute("""
                SELECT order_id, order_date, status, total_cents FROM orders
                WHERE customer_id = ? ORDER BY order_date DESC""", (row["customer_id"],)).fetchall()
        return Customer(**dict(row), orders=[OrderSummary(**dict(r)) for r in orders])

    def get_invoice(self, order_id: int) -> Invoice:
        with self._conn() as conn:
            self._order_row(conn, order_id)
            row = conn.execute("SELECT * FROM invoices WHERE order_id = ?", (order_id,)).fetchone()
            if row is None:
                raise ShopError(f"Order {order_id} has no invoice yet. "
                                "Invoices are issued when the order ships.")
            o = conn.execute("""
                SELECT o.customer_id, o.payment_method, o.payment_status, o.shipping_cents,
                       c.first_name || ' ' || c.last_name AS customer_name
                FROM orders o JOIN customers c USING (customer_id) WHERE o.order_id = ?""",
                             (order_id,)).fetchone()
            items = self._items(conn, order_id)
        return Invoice(**dict(row), **dict(o), items=items)

    def search_docs(self, query: str, top_k: int = 3) -> DocSearchResult:
        top_k = max(1, min(int(top_k), 10))
        if self._chunks is None:
            self._chunks = _load_chunks(self.docs_dir)
        chunks = self._chunks
        groups = [[t] + SYNONYMS.get(t, []) for t in dict.fromkeys(_tokens(query))]
        n = len(chunks)
        idf = []
        for alts in groups:
            df = sum(any(a in c["_hay"] for a in alts) for c in chunks)
            idf.append(math.log(1 + n / df) if df else 0.0)
        scored = []
        for c in chunks:
            score = 0.0
            for alts, w in zip(groups, idf):
                if any(a in c["_hay"] for a in alts):
                    score += w
                    if any(a in fold(c["title"]) for a in alts):
                        score += 1.0  # the doc is about it, not only mentions it
            if score:
                scored.append((score, c))
        scored.sort(key=lambda sc: (-sc[0], sc[1]["source"], sc[1]["section"]))
        hits = [DocHit(score=round(s, 3), **{k: v for k, v in c.items() if not k.startswith("_")})
                for s, c in scored[:top_k]]
        return DocSearchResult(query=query, hits=hits)

    def create_ticket(self, category: str, priority: str, subject: str, description: str,
                      order_id: Optional[int] = None, customer_id: Optional[str] = None,
                      language: Optional[str] = None) -> Ticket:
        try:
            inp = CreateTicketInput(
                category=category, priority=priority, subject=(subject or "").strip(),
                description=(description or "").strip(),
                customer_id=normalize_customer_id(customer_id) if customer_id else None,
                order_id=order_id, language=language)
        except ValidationError as e:
            raise ShopError(_first_error(e)) from None
        with self._conn() as conn:
            cust = inp.customer_id
            if cust and conn.execute("SELECT 1 FROM customers WHERE customer_id = ?",
                                     (cust,)).fetchone() is None:
                raise ShopError(f"No customer with id {cust} exists.")
            if inp.order_id is not None:
                owner = self._order_row(conn, inp.order_id)["customer_id"]
                if cust and cust != owner:
                    raise ShopError(f"Order {inp.order_id} does not belong to customer {cust}.")
                cust = owner  # filled from the order when the caller left it out
            created = self._now()
            cur = conn.execute("""INSERT INTO tickets (customer_id, order_id, category, priority, status,
                                      language, subject, description, created_at)
                                  VALUES (?, ?, ?, ?, 'open', ?, ?, ?, ?)""",
                               (cust, inp.order_id, inp.category, inp.priority, inp.language,
                                inp.subject, inp.description, created))
            ticket_id = cur.lastrowid
        return Ticket(ticket_id=ticket_id, customer_id=cust, order_id=inp.order_id,
                      category=inp.category, priority=inp.priority, status="open",
                      language=inp.language, subject=inp.subject, description=inp.description,
                      created_at=created)

    def list_tickets(self) -> list[Ticket]:
        """All tickets, oldest first. For the evaluation and the demo; not exposed as a tool."""
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM tickets ORDER BY ticket_id").fetchall()
        return [Ticket(**dict(r)) for r in rows]


def _first_error(e: ValidationError) -> str:
    err = e.errors()[0]
    field = ".".join(str(x) for x in err["loc"]) or "input"
    return f"Invalid {field}: {err['msg']}"
