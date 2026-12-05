"""Build the mock shop backend for the fictional VoltMarkt GmbH.

Creates, from a fixed random seed:
  * data/shop/voltmarkt.db   SQLite database (customers, orders, items, invoices, returns, ...)
  * data/shop/products/*.md  one Markdown page per product (for RAG)

Policies in data/shop/policies/ are hand-written and not touched by this script.

Everything is fictional: names are drawn from common first/last name lists and
combined at random, e-mail addresses use reserved example domains, phone numbers
use the range reserved for fiction, and tracking numbers are random digits.

The script uses only the Python standard library, so the output does not depend
on the version of a third-party faker package.

Usage:
    python data/shop/seed_shop.py                  # writes next to this file
    python data/shop/seed_shop.py --out-dir /tmp/x --seed 42
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import sqlite3
import sys
import tempfile
from datetime import date, datetime, time, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from catalog import PRODUCTS  # noqa: E402

DEFAULT_SEED = 42
N_CUSTOMERS = 200
N_ORDERS = 500
FIRST_ORDER_NO = 10001  # orders are 10001..10500, so e.g. 10482 always exists

# "Today" inside the mock world. Fixed so that order statuses never change
# between runs. Tools and agents should read it from the shop_meta table.
REFERENCE_DATE = date(2026, 12, 1)
ORDER_WINDOW_START = date(2026, 6, 1)
BLACK_FRIDAY_WEEK = (date(2026, 11, 23), date(2026, 11, 30))

VAT_RATE = 0.19
FREE_SHIPPING_FROM_CENTS = 5000
SHIPPING_CENTS = 495
RETURN_WINDOW_DAYS = 30
INVOICE_PAYMENT_TERM_DAYS = 14

SHOP = {
    "name": "VoltMarkt GmbH",
    "url": "https://voltmarkt.example",
    "support_email": "service@voltmarkt.example",
}

# --------------------------------------------------------------------------- #
# Name and address pools
# --------------------------------------------------------------------------- #

DE_FIRST = [
    "Anna", "Lena", "Laura", "Julia", "Sarah", "Lea", "Hannah", "Marie", "Sophie", "Katharina",
    "Johanna", "Clara", "Emma", "Mia", "Charlotte", "Franziska", "Sabine", "Petra", "Monika", "Ursula",
    "Andrea", "Claudia", "Birgit", "Stefanie", "Nicole", "Jana", "Carina", "Ayşe", "Elif", "Natalia",
    "Lukas", "Leon", "Jonas", "Felix", "Maximilian", "Paul", "Tim", "Jan", "Niklas", "Moritz",
    "Florian", "Tobias", "Sebastian", "Alexander", "Philipp", "Daniel", "Thomas", "Michael", "Andreas", "Stefan",
    "Markus", "Christian", "Martin", "Jürgen", "Klaus", "Wolfgang", "Uwe", "Dieter", "Mehmet", "Emre",
]
DE_LAST = [
    "Müller", "Schmidt", "Schneider", "Fischer", "Weber", "Meyer", "Wagner", "Becker", "Schulz", "Hoffmann",
    "Schäfer", "Koch", "Bauer", "Richter", "Klein", "Wolf", "Schröder", "Neumann", "Schwarz", "Zimmermann",
    "Braun", "Krüger", "Hofmann", "Hartmann", "Lange", "Schmitt", "Werner", "Schmitz", "Krause", "Meier",
    "Lehmann", "Schmid", "Schulze", "Maier", "Köhler", "Herrmann", "König", "Walter", "Mayer", "Huber",
    "Kaiser", "Fuchs", "Peters", "Lang", "Scholz", "Möller", "Weiß", "Jung", "Hahn", "Vogel",
    "Friedrich", "Keller", "Günther", "Frank", "Berger", "Winkler", "Roth", "Beck", "Lorenz", "Baumann",
    "Yılmaz", "Kaya", "Nowak", "Kowalski", "Popescu",
]
# English-speaking customers living in Germany (expats, students, ...).
EN_FIRST = [
    "James", "Emily", "Oliver", "Olivia", "Jack", "Amelia", "Harry", "Isla", "George", "Ava",
    "Noah", "Grace", "Ethan", "Chloe", "Liam", "Sophia", "Ryan", "Megan", "Daniel", "Hannah",
    "Priya", "Arjun", "Rahul", "Ananya", "Wei", "Mei", "Carlos", "Lucía", "Mateo", "Fatima",
]
EN_LAST = [
    "Smith", "Jones", "Taylor", "Brown", "Williams", "Wilson", "Johnson", "Davies", "Evans", "Thomas",
    "Roberts", "Walker", "Wright", "Thompson", "White", "Hughes", "Edwards", "Green", "Hall", "Wood",
    "Patel", "Sharma", "Singh", "Chen", "Wang", "Li", "García", "Rodríguez", "Murphy", "O'Brien",
]

# Real German cities with one plausible postal code each (public information).
CITIES = [
    ("Berlin", "10115"), ("Berlin", "10437"), ("Berlin", "10999"), ("Berlin", "12047"),
    ("Hamburg", "20095"), ("Hamburg", "22765"), ("München", "80331"), ("München", "80799"),
    ("Köln", "50667"), ("Köln", "50823"), ("Frankfurt am Main", "60311"), ("Frankfurt am Main", "60486"),
    ("Stuttgart", "70173"), ("Düsseldorf", "40210"), ("Leipzig", "04109"), ("Dresden", "01067"),
    ("Hannover", "30159"), ("Nürnberg", "90402"), ("Bremen", "28195"), ("Essen", "45127"),
    ("Dortmund", "44137"), ("Bonn", "53111"), ("Mannheim", "68159"), ("Karlsruhe", "76133"),
    ("Freiburg im Breisgau", "79098"), ("Heidelberg", "69117"), ("Münster", "48143"), ("Augsburg", "86150"),
    ("Kiel", "24103"), ("Rostock", "18055"), ("Potsdam", "14467"), ("Erfurt", "99084"),
    ("Mainz", "55116"), ("Regensburg", "93047"), ("Göttingen", "37073"), ("Aachen", "52062"),
]
STREETS = [
    "Hauptstraße", "Bahnhofstraße", "Gartenstraße", "Schulstraße", "Dorfstraße", "Bergstraße",
    "Lindenstraße", "Kirchstraße", "Waldstraße", "Ringstraße", "Mühlenweg", "Birkenweg",
    "Am Markt", "Goethestraße", "Schillerstraße", "Rosenweg", "Friedrichstraße", "Parkstraße",
    "Feldstraße", "Wiesenweg", "Kastanienallee", "Mozartstraße", "Uhlandstraße", "Eichendorffweg",
]
EMAIL_DOMAINS = ["example.com", "example.org", "example.net", "mail.example", "post.example"]

PAYMENT_METHODS = [  # (code, label, weight)
    ("paypal", "PayPal", 35),
    ("credit_card", "Kreditkarte", 25),
    ("invoice", "Rechnung", 20),
    ("sepa", "SEPA-Lastschrift", 12),
    ("instant_transfer", "Sofortüberweisung", 8),
]
CARRIERS = [("DHL", 60), ("DPD", 20), ("Hermes", 15), ("GLS", 5)]

RETURN_REASONS = {
    "de": [
        ("Gefällt mir nicht", "changed_mind"),
        ("Artikel defekt", "defective"),
        ("Falscher Artikel geliefert", "wrong_item"),
        ("Passt nicht zu meinem Gerät", "incompatible"),
        ("Beim Transport beschädigt", "damaged_in_transit"),
        ("Woanders günstiger gefunden", "changed_mind"),
    ],
    "en": [
        ("Changed my mind", "changed_mind"),
        ("Item is defective", "defective"),
        ("Wrong item delivered", "wrong_item"),
        ("Not compatible with my device", "incompatible"),
        ("Damaged during shipping", "damaged_in_transit"),
    ],
}

SCHEMA = """
CREATE TABLE shop_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE products (
    sku              TEXT PRIMARY KEY,
    name             TEXT NOT NULL,
    category         TEXT NOT NULL,
    brand            TEXT NOT NULL,
    price_cents      INTEGER NOT NULL,           -- gross, incl. 19 % VAT
    stock            INTEGER NOT NULL,
    warranty_months  INTEGER NOT NULL,
    has_usb_c        INTEGER NOT NULL CHECK (has_usb_c IN (0, 1)),
    return_exception TEXT,                       -- NULL = normal 30-day return
    doc_path         TEXT NOT NULL               -- product page, relative to data/shop/
);

CREATE TABLE customers (
    customer_id        TEXT PRIMARY KEY,         -- e.g. KD-100042
    first_name         TEXT NOT NULL,
    last_name          TEXT NOT NULL,
    email              TEXT NOT NULL UNIQUE,
    phone              TEXT,
    street             TEXT NOT NULL,
    postal_code        TEXT NOT NULL,
    city               TEXT NOT NULL,
    country            TEXT NOT NULL DEFAULT 'DE',
    preferred_language TEXT NOT NULL CHECK (preferred_language IN ('de', 'en')),
    created_at         TEXT NOT NULL
);

CREATE TABLE orders (
    order_id           INTEGER PRIMARY KEY,      -- e.g. 10482
    customer_id        TEXT NOT NULL REFERENCES customers(customer_id),
    order_date         TEXT NOT NULL,            -- ISO timestamp, Europe/Berlin local time
    status             TEXT NOT NULL CHECK (status IN (
                           'processing', 'shipped', 'delayed', 'delivered',
                           'cancelled', 'return_requested', 'returned')),
    payment_method     TEXT NOT NULL,
    payment_status     TEXT NOT NULL CHECK (payment_status IN (
                           'paid', 'open', 'overdue', 'refunded', 'partially_refunded')),
    subtotal_cents     INTEGER NOT NULL,
    shipping_cents     INTEGER NOT NULL,
    total_cents        INTEGER NOT NULL,         -- gross, incl. VAT
    carrier            TEXT,
    tracking_number    TEXT,
    shipped_at         TEXT,
    delivered_at       TEXT,
    expected_delivery  TEXT,
    ship_street        TEXT NOT NULL,
    ship_postal_code   TEXT NOT NULL,
    ship_city          TEXT NOT NULL
);

CREATE TABLE order_items (
    order_id         INTEGER NOT NULL REFERENCES orders(order_id),
    line_no          INTEGER NOT NULL,
    sku              TEXT NOT NULL REFERENCES products(sku),
    quantity         INTEGER NOT NULL CHECK (quantity > 0),
    unit_price_cents INTEGER NOT NULL,
    PRIMARY KEY (order_id, line_no)
);

CREATE TABLE invoices (
    invoice_number TEXT PRIMARY KEY,             -- e.g. RE-2026-004821
    order_id       INTEGER NOT NULL UNIQUE REFERENCES orders(order_id),
    issue_date     TEXT NOT NULL,
    due_date       TEXT,                         -- only for payment method 'invoice'
    net_cents      INTEGER NOT NULL,
    vat_cents      INTEGER NOT NULL,
    gross_cents    INTEGER NOT NULL
);

CREATE TABLE returns (
    rma_number     TEXT PRIMARY KEY,             -- e.g. RMA-10482-1
    order_id       INTEGER NOT NULL REFERENCES orders(order_id),
    sku            TEXT NOT NULL REFERENCES products(sku),
    quantity       INTEGER NOT NULL,
    reason_text    TEXT NOT NULL,                -- as written by the customer
    reason_code    TEXT NOT NULL,
    status         TEXT NOT NULL CHECK (status IN ('requested', 'received', 'refunded', 'rejected')),
    requested_at   TEXT NOT NULL,
    refund_cents   INTEGER,
    note           TEXT
);

-- Written by the agents (create_ticket). Empty after seeding.
CREATE TABLE tickets (
    ticket_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id  TEXT REFERENCES customers(customer_id),
    order_id     INTEGER REFERENCES orders(order_id),
    category     TEXT NOT NULL CHECK (category IN (
                     'order_status', 'return', 'invoice', 'product_question',
                     'complaint', 'other')),
    priority     TEXT NOT NULL CHECK (priority IN ('low', 'normal', 'high', 'urgent')),
    status       TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'pending', 'closed')),
    language     TEXT CHECK (language IN ('de', 'en')),
    subject      TEXT NOT NULL,
    description  TEXT NOT NULL,
    created_at   TEXT NOT NULL
);

CREATE INDEX idx_orders_customer ON orders(customer_id);
CREATE INDEX idx_customers_email ON customers(email);
CREATE INDEX idx_returns_order   ON returns(order_id);
"""


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def to_cents(eur: float) -> int:
    return int(round(eur * 100))


def iso(d: date | datetime | None) -> str | None:
    if d is None:
        return None
    if isinstance(d, datetime):
        return d.isoformat(timespec="seconds")
    return d.isoformat()


def ascii_fold(s: str) -> str:
    table = str.maketrans({
        "ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue",
        "ş": "s", "ı": "i", "é": "e", "í": "i", "á": "a", "ó": "o", "'": "", " ": "",
    })
    return s.translate(table).lower()


def weighted(rng: random.Random, pairs):
    """Pick one item from [(item, weight), ...]."""
    items, weights = zip(*pairs)
    return rng.choices(items, weights=weights, k=1)[0]


def tracking_number(rng: random.Random, carrier: str) -> str:
    digits = lambda n: "".join(str(rng.randrange(10)) for _ in range(n))  # noqa: E731
    return {
        "DHL": "00340434" + digits(12),
        "DPD": "0" + digits(13),
        "Hermes": "H10" + digits(17),
        "GLS": digits(11),
    }[carrier]


# --------------------------------------------------------------------------- #
# Generators
# --------------------------------------------------------------------------- #

def make_products():
    rows = []
    for p in PRODUCTS:
        rows.append({
            "sku": p["sku"],
            "name": p["name"],
            "category": p["category"],
            "brand": p["brand"],
            "price_cents": to_cents(p["price_eur"]),
            "stock": p["stock"],
            "warranty_months": p["warranty_months"],
            "has_usb_c": int(p["usb_c"]),
            "return_exception": p["return_exception"],
            "doc_path": f"products/{p['sku']}-{p['slug']}.md",
        })
    return rows


def make_customers(rng: random.Random):
    customers, used_emails = [], set()
    phones = rng.sample(range(1000), N_CUSTOMERS)
    for i in range(N_CUSTOMERS):
        lang = "en" if rng.random() < 0.30 else "de"
        first = rng.choice(EN_FIRST if lang == "en" else DE_FIRST)
        last = rng.choice(EN_LAST if lang == "en" else DE_LAST)

        f, l = ascii_fold(first), ascii_fold(last)
        pattern = rng.choice(["{f}.{l}", "{f}{l}", "{f0}.{l}", "{l}.{f}", "{f}_{l}{n}", "{f}{n}"])
        local = pattern.format(f=f, l=l, f0=f[0], n=rng.randint(1, 99))
        email = f"{local}@{rng.choice(EMAIL_DOMAINS)}"
        while email in used_emails:
            email = f"{local}{rng.randint(1, 999)}@{rng.choice(EMAIL_DOMAINS)}"
        used_emails.add(email)

        city, plz = rng.choice(CITIES)
        street = f"{rng.choice(STREETS)} {rng.randint(1, 120)}{rng.choice(['', '', '', 'a', 'b'])}"
        created = date(2023, 1, 1) + timedelta(days=rng.randrange((date(2026, 11, 20) - date(2023, 1, 1)).days))
        # 030 23125 000-999 is a Berlin range reserved for films and fiction.
        phone = f"+49 30 23125{phones[i]:03d}" if rng.random() < 0.7 else None

        customers.append({
            "customer_id": f"KD-{100001 + i}",
            "first_name": first,
            "last_name": last,
            "email": email,
            "phone": phone,
            "street": street,
            "postal_code": plz,
            "city": city,
            "country": "DE",
            "preferred_language": lang,
            "created_at": iso(created),
        })
    return customers


def make_order_dates(rng: random.Random):
    span = (REFERENCE_DATE - ORDER_WINDOW_START).days
    bf_start, bf_end = BLACK_FRIDAY_WEEK
    stamps = []
    for _ in range(N_ORDERS):
        if rng.random() < 0.12:  # Black Friday spike
            d = bf_start + timedelta(days=rng.randint(0, (bf_end - bf_start).days))
        else:
            # mild upward trend towards the end of the year
            d = ORDER_WINDOW_START + timedelta(days=int(span * (rng.random() ** 0.8)))
        t = time(rng.choice([7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 20, 21, 21, 22, 23]),
                 rng.randrange(60), rng.randrange(60))
        stamps.append(datetime.combine(min(d, REFERENCE_DATE), t))
    return sorted(stamps)


def make_orders(rng: random.Random, customers, products):
    # Repeat buyers: a few customers order a lot, many order once or never.
    cust_weights = [rng.lognormvariate(0, 0.9) for _ in customers]
    product_weights = [
        3.0 if p["price_cents"] < 3000 else 1.8 if p["price_cents"] < 10000 else 1.0
        for p in products
    ]

    orders, items, invoices, returns = [], [], [], []
    invoice_seq = 4000

    for idx, ordered_at in enumerate(make_order_dates(rng)):
        order_id = FIRST_ORDER_NO + idx
        order_day = ordered_at.date()
        age = (REFERENCE_DATE - order_day).days

        eligible = [i for i, c in enumerate(customers) if c["created_at"] <= iso(order_day)]
        ci = rng.choices(eligible, weights=[cust_weights[i] for i in eligible], k=1)[0]
        cust = customers[ci]

        # --- line items -------------------------------------------------------
        n_lines = rng.choices([1, 2, 3], weights=[65, 25, 10], k=1)[0]
        chosen = []
        while len(chosen) < n_lines:
            p = rng.choices(products, weights=product_weights, k=1)[0]
            if p not in chosen:
                chosen.append(p)
        lines = []
        for ln, p in enumerate(chosen, start=1):
            qty = rng.choices([1, 2, 3], weights=[85, 12, 3], k=1)[0] if p["price_cents"] < 5000 else 1
            lines.append({"order_id": order_id, "line_no": ln, "sku": p["sku"],
                          "quantity": qty, "unit_price_cents": p["price_cents"]})
        subtotal = sum(l["quantity"] * l["unit_price_cents"] for l in lines)
        shipping = 0 if subtotal >= FREE_SHIPPING_FROM_CENTS else SHIPPING_CENTS
        total = subtotal + shipping

        payment_method = weighted(rng, [(m[0], m[2]) for m in PAYMENT_METHODS])
        carrier = weighted(rng, CARRIERS)

        # --- lifecycle --------------------------------------------------------
        status, payment_status = "processing", "paid"
        shipped_at = delivered_at = expected = tracking = None
        ship_carrier = None

        if age >= 1 and rng.random() < 0.03:
            status = "cancelled"
            payment_status = "refunded"
        elif age <= 1:
            status = "processing"
            expected = order_day + timedelta(days=3)
        else:
            shipped_at = datetime.combine(order_day + timedelta(days=1),
                                          time(rng.randint(8, 17), rng.randrange(60)))
            ship_carrier = carrier
            tracking = tracking_number(rng, carrier)
            transit = rng.choices([1, 2, 3], weights=[55, 35, 10], k=1)[0]
            expected = shipped_at.date() + timedelta(days=transit)
            if age <= 4 or shipped_at.date() + timedelta(days=transit) >= REFERENCE_DATE:
                status = "shipped"
            elif 7 <= age <= 30 and rng.random() < 0.15:
                status = "delayed"  # stuck at the carrier, no delivery scan
            else:
                status = "delivered"
                delivered_at = datetime.combine(expected, time(rng.randint(9, 19), rng.randrange(60)))

        if payment_method == "invoice" and status != "cancelled":
            if age <= INVOICE_PAYMENT_TERM_DAYS + 1:
                payment_status = "open"
            elif age > 30 and rng.random() < 0.12:
                payment_status = "overdue"

        # --- invoice (issued when the parcel leaves the warehouse) ------------
        if shipped_at is not None:
            invoice_seq += 1
            net = int(round(total / (1 + VAT_RATE)))
            invoices.append({
                "invoice_number": f"RE-{shipped_at.year}-{invoice_seq:06d}",
                "order_id": order_id,
                "issue_date": iso(shipped_at.date()),
                "due_date": iso(shipped_at.date() + timedelta(days=INVOICE_PAYMENT_TERM_DAYS))
                if payment_method == "invoice" else None,
                "net_cents": net,
                "vat_cents": total - net,
                "gross_cents": total,
            })

        # --- returns ----------------------------------------------------------
        days_since_delivery = (REFERENCE_DATE - delivered_at.date()).days if delivered_at else 0
        roll = rng.random()
        if status == "delivered" and days_since_delivery >= 2 and roll < 0.12:
            line = rng.choice(lines)
            late = roll < 0.01 and days_since_delivery > 40  # outside the return window
            if late:
                requested = delivered_at.date() + timedelta(days=rng.randint(35, days_since_delivery - 1))
            else:
                requested = delivered_at.date() + timedelta(
                    days=rng.randint(1, min(RETURN_WINDOW_DAYS - 2, days_since_delivery - 1)))
            reasons = RETURN_REASONS[cust["preferred_language"]]
            if late:  # defects after 30 days are warranty cases, not returns
                reasons = [r for r in reasons if r[1] in ("changed_mind", "incompatible")]
            reason_text, reason_code = rng.choice(reasons)
            product = next(p for p in PRODUCTS if p["sku"] == line["sku"])
            days_open = (REFERENCE_DATE - requested).days
            refund, note = None, None
            if late:
                r_status = "rejected"
                note = f"Rückgabefrist ({RETURN_WINDOW_DAYS} Tage ab Lieferung) überschritten."
            elif "Hygiene" in (product["return_exception"] or "") and reason_code == "changed_mind":
                r_status = "rejected"
                note = "Hygieneversiegelung geöffnet, Rückgabe ausgeschlossen."
            elif days_open <= 5:
                r_status = "requested"
            elif days_open <= 9:
                r_status = "received"
            else:
                r_status = "refunded"
                refund = line["unit_price_cents"]
            returns.append({
                "rma_number": f"RMA-{order_id}-1",
                "order_id": order_id,
                "sku": line["sku"],
                "quantity": 1,
                "reason_text": reason_text,
                "reason_code": reason_code,
                "status": r_status,
                "requested_at": iso(requested),
                "refund_cents": refund,
                "note": note,
            })
            if r_status in ("requested", "received"):
                status = "return_requested"
            elif r_status == "refunded":
                status = "returned"
                full = len(lines) == 1 and line["quantity"] == 1
                payment_status = "refunded" if full else "partially_refunded"

        orders.append({
            "order_id": order_id,
            "customer_id": cust["customer_id"],
            "order_date": iso(ordered_at),
            "status": status,
            "payment_method": payment_method,
            "payment_status": payment_status,
            "subtotal_cents": subtotal,
            "shipping_cents": shipping,
            "total_cents": total,
            "carrier": ship_carrier,
            "tracking_number": tracking,
            "shipped_at": iso(shipped_at),
            "delivered_at": iso(delivered_at),
            "expected_delivery": iso(expected) if status in ("processing", "shipped", "delayed") else None,
            "ship_street": cust["street"],
            "ship_postal_code": cust["postal_code"],
            "ship_city": cust["city"],
        })
        items.extend(lines)

    return orders, items, invoices, returns


# --------------------------------------------------------------------------- #
# Product pages
# --------------------------------------------------------------------------- #

def eur(amount: float) -> str:
    return f"{amount:,.2f} €".replace(",", "X").replace(".", ",").replace("X", ".")


def render_product_page(p: dict) -> str:
    out = [
        "---",
        f"sku: {p['sku']}",
        f"name: \"{p['name'].replace(chr(34), chr(92) + chr(34))}\"",
        f"brand: {p['brand']}",
        f"category: {p['category']}",
        f"price_eur: {p['price_eur']:.2f}",
        f"has_usb_c: {'true' if p['usb_c'] else 'false'}",
        f"warranty_months: {p['warranty_months']}",
        f"url: {SHOP['url']}/produkte/{p['slug']}",
        "language: de",
        "---",
        "",
        f"# {p['name']}",
        "",
        f"**Artikelnummer:** {p['sku']}  ",
        f"**Preis:** {eur(p['price_eur'])} inkl. 19 % MwSt., zzgl. Versand  ",
        f"**Marke:** {p['brand']}  ",
        f"**Herstellergarantie:** {p['warranty_months']} Monate (zusätzlich zur gesetzlichen Gewährleistung)",
        "",
        "## Beschreibung",
        "",
        p["description"],
        "",
        "## Technische Daten",
        "",
        "| Merkmal | Wert |",
        "|---|---|",
    ]
    out += [f"| {k} | {v} |" for k, v in p["specs"].items()]
    out += ["", "## Lieferumfang", ""] + [f"- {x}" for x in p["in_box"]]
    out += ["", "## Kompatibilität", ""] + [f"- {x}" for x in p["compatibility"]]
    out += ["", "## Rückgabe", ""]
    if p["return_exception"]:
        out.append(f"30 Tage Rückgaberecht. **Einschränkung:** {p['return_exception']} "
                   "Details siehe Rückgabe- und Widerrufsbedingungen.")
    else:
        out.append("30 Tage Rückgaberecht ab Lieferung. Details siehe Rückgabe- und Widerrufsbedingungen.")
    if p["faq"]:
        out += ["", "## Häufige Fragen", ""]
        for q, a in p["faq"]:
            out += [f"**{q}**  ", a, ""]
    return "\n".join(out).rstrip() + "\n"


def write_product_pages(out_dir: Path):
    pages = out_dir / "products"
    pages.mkdir(parents=True, exist_ok=True)
    for p in PRODUCTS:
        path = pages / f"{p['sku']}-{p['slug']}.md"
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(render_product_page(p))


# --------------------------------------------------------------------------- #
# Database
# --------------------------------------------------------------------------- #

def insert(conn: sqlite3.Connection, table: str, rows: list[dict]):
    if not rows:
        return
    cols = list(rows[0])
    conn.executemany(
        f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
        [tuple(r[c] for c in cols) for r in rows],
    )


def build_database(db_path: Path, seed: int):
    rng = random.Random(seed)
    products = make_products()
    customers = make_customers(rng)
    orders, items, invoices, returns = make_orders(rng, customers, products)

    # Build in a temp dir, then copy over the target. This never deletes a file
    # in the repo, which keeps it working on mounted / synced folders.
    tmp_dir = tempfile.mkdtemp(prefix="voltmarkt-")
    tmp_db = Path(tmp_dir) / "voltmarkt.db"
    conn = sqlite3.connect(tmp_db)
    try:
        conn.executescript(SCHEMA)
        insert(conn, "shop_meta", [
            {"key": "shop_name", "value": SHOP["name"]},
            {"key": "shop_url", "value": SHOP["url"]},
            {"key": "support_email", "value": SHOP["support_email"]},
            {"key": "reference_date", "value": iso(REFERENCE_DATE)},
            {"key": "currency", "value": "EUR"},
            {"key": "vat_rate", "value": str(VAT_RATE)},
            {"key": "return_window_days", "value": str(RETURN_WINDOW_DAYS)},
            {"key": "free_shipping_from_cents", "value": str(FREE_SHIPPING_FROM_CENTS)},
            {"key": "shipping_cents", "value": str(SHIPPING_CENTS)},
            {"key": "seed", "value": str(seed)},
        ])
        insert(conn, "products", products)
        insert(conn, "customers", customers)
        insert(conn, "orders", orders)
        insert(conn, "order_items", items)
        insert(conn, "invoices", invoices)
        insert(conn, "returns", returns)
        conn.commit()
    finally:
        conn.close()

    db_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(tmp_db, db_path)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return {
        "products": len(products), "customers": len(customers), "orders": len(orders),
        "order_items": len(items), "invoices": len(invoices), "returns": len(returns),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent,
                        help="where voltmarkt.db and products/ are written (default: data/shop)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    counts = build_database(args.out_dir / "voltmarkt.db", args.seed)
    write_product_pages(args.out_dir)
    print(f"VoltMarkt seed {args.seed} -> {args.out_dir}")
    for k, v in counts.items():
        print(f"  {k:<12} {v}")


if __name__ == "__main__":
    main()
