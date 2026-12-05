# VoltMarkt GmbH: mock shop data

Fictional German online electronics shop used as the backend for the agents' tools
(`lookup_order`, `create_ticket`, ...) and as the document base for RAG.
All people, brands, products, addresses and numbers are invented.

## Rebuild

```bash
python data/shop/seed_shop.py            # seed 42, writes voltmarkt.db + products/
python data/shop/seed_shop.py --seed 7   # a different but equally valid shop
```

Standard library only. The same seed always gives the same rows and the same
Markdown (checked in `tests/test_shop_seed.py`). `voltmarkt.db` is git-ignored;
the Markdown is committed so the RAG documents are reviewable in diffs.

## Contents

| Path | What |
|---|---|
| `catalog.py` | 20 products; single source for the DB table and the product pages |
| `seed_shop.py` | builds `voltmarkt.db` and `products/*.md` |
| `products/` | one German product page per SKU (front matter + specs + FAQ) |
| `policies/` | hand-written policies: returns, shipping, payment/invoices, warranty, contact/complaints |

Docs are German on purpose: English emails must be answered from German
documents, which the evaluation splits out by language.

## The mock world

* **Reference date:** 2026-12-01 (stored in `shop_meta.reference_date`). Treat it as "today" when
  judging delays or return windows, not the real clock.
* **Orders** 10001 to 10500, June to November 2026, with a Black Friday spike.
* **Prices** are gross in euro cents incl. 19 % VAT. Shipping 4.95 €, free from 50 €.
* **Returns** 30 days from delivery; exceptions for in-ear headphones (hygiene seal) and
  phones/tablets (factory reset).

## Schema

| Table | Key columns |
|---|---|
| `shop_meta` | key/value: reference date, VAT, shipping rules, seed |
| `products` | `sku` (VM-1001), price_cents, stock, has_usb_c, return_exception, doc_path |
| `customers` | `customer_id` (KD-100001), name, email, address, preferred_language (`de`/`en`) |
| `orders` | `order_id` (10482), status, payment_method, payment_status, totals, carrier, tracking, dates |
| `order_items` | order_id, line_no, sku, quantity, unit_price_cents |
| `invoices` | `invoice_number` (RE-2026-004821), order_id, issue/due date, net/VAT/gross |
| `returns` | `rma_number` (RMA-10482-1), sku, reason, status, refund, note |
| `tickets` | empty; filled by the agents' `create_ticket` tool |

Order status values: `processing`, `shipped`, `delayed`, `delivered`, `cancelled`,
`return_requested`, `returned`. Payment status: `paid`, `open`, `overdue`, `refunded`,
`partially_refunded`.

## Cases the emails can build on

| Intent | Useful rows |
|---|---|
| Order status | `shipped` orders with tracking, `delayed` orders past their expected date, `processing` orders |
| Return / refund | delivered orders inside/outside the 30-day window, open RMAs, rejected returns (hygiene seal, deadline) |
| Invoice | every shipped order has an invoice; `open` and `overdue` invoices for payment method `invoice` |
| Product question | USB-C yes/no pairs: VM-1001 vs VM-1002 charger, VM-1008 vs VM-1009 monitor |
| Complaint | `delayed` orders, `damaged_in_transit` returns |

Contact data is safe by construction: e-mails use `example.*` / `*.example` domains and
phone numbers use `+49 30 23125xxx`, a Berlin range reserved for fiction.
