# Shop tools (MCP server)

The five tools the agents use to act on the VoltMarkt shop. Names and arguments match
the gold labels in `data/emails/gold/` exactly; the tests fail if they drift apart.

| Tool | Arguments | Returns | Writes |
|---|---|---|---|
| `lookup_order` | `order_id: int` | status, items, carrier, tracking, dates, `delivery_overdue`, invoice number, returns | no |
| `lookup_customer` | `email: str` | contact data, preferred language, all orders | no |
| `get_invoice` | `order_id: int` | invoice number, dates, net / VAT / gross, shipping, items, payment status | no |
| `search_docs` | `query: str`, `top_k: int = 3` | best matching sections of product pages and policies | no |
| `create_ticket` | `category`, `priority`, `subject`, `description`, `order_id?`, `customer_id?`, `language?` | the new ticket | `tickets` |

Returns, invoice corrections and complaints all become tickets (`category` = `return`,
`invoice`, `complaint`, ...). If `order_id` is given and `customer_id` is not, the
customer is filled in from the order; if both are given they must match.

Money is in euro cents (gross) with a matching `*_eur` field. "Today" is the shop's
reference date (2026-12-01), never the real clock.

## Run

```bash
python data/shop/seed_shop.py                       # build data/shop/voltmarkt.db first
python -m src.tools.server                          # stdio, for agents and MCP clients
python -m src.tools.server --db /tmp/run1.db        # another database (one per eval run)
python -m src.tools.server --transport streamable-http
```

From Python without MCP (baseline, tests):

```python
from src.tools.shop import ShopDB
shop = ShopDB()                      # or ShopDB(ShopDB.fresh_copy(seed_db, "eval/runs/r1.db"))
shop.lookup_order(10482)
```

## Files

| File | What |
|---|---|
| `shop.py` | the tool logic over SQLite, no MCP dependency; raises `ShopError` for expected failures |
| `server.py` | thin MCP layer (`mcp` 2.x `MCPServer`); turns `ShopError` into an error result the model can read |
| `../schemas.py` | Pydantic models for every tool result and the ticket input |

## Notes

* `search_docs` is a keyword stand-in (umlaut folding, a small English-to-German word list,
  IDF weighting) over `data/shop/products/` and `data/shop/policies/`. The Qdrant +
  reranking retriever replaces its body later; the signature stays.
* Expected failures (unknown order, invoice not issued yet, invalid ticket) come back as
  MCP error results with a one-line message and write nothing.
