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
| `retrieval.py` | search_docs retrievers: Qdrant hybrid + reranker, and the old keyword stand-in |
| `server.py` | thin MCP layer (`mcp` 2.x `MCPServer`); turns `ShopError` into an error result the model can read |
| `../schemas.py` | Pydantic models for every tool result and the ticket input |

## Notes

* `search_docs` searches the ~160 sections of `data/shop/products/` and `data/shop/policies/`
  with the retriever in `retrieval.py` (see "Search" below). Same name and arguments as before.
* Expected failures (unknown order, invoice not issued yet, invalid ticket) come back as
  MCP error results with a one-line message and write nothing.

## Search (`search_docs`)

The docs are German, the emails German or English, so retrieval has to work across languages.

1. **Dense**: `paraphrase-multilingual-mpnet-base-v2` embeds German sections and German or
   English questions into one vector space.
2. **Sparse**: BM25-style keyword vectors (umlaut folding, English-to-German word list,
   5-letter prefixes for German word forms) for exact terms like `VM-1017`, `65W`, `IPX4`.
   Qdrant applies the IDF weights.
3. **Fusion + rerank**: Qdrant merges the top 20 of both with Reciprocal Rank Fusion, then the
   multilingual cross-encoder `bge-reranker-v2-m3` (int8) re-scores them and the best `top_k` are returned.

Qdrant runs in-process (`:memory:`), so there is no server to start. Document embeddings are
cached in `.cache/index/` and rebuilt automatically when a doc or the model changes.
Set `QDRANT_URL` to use a Qdrant server instead (e.g. the later docker-compose service).

```bash
python -m src.tools.retrieval build                       # one time: download models (~1.6 GB) into .cache/
python -m src.tools.retrieval search "Can I return opened earbuds?"
python -m eval.retrieval_bench --show-misses             # compare all modes on 46 + 5 labelled queries
```

| Mode (`--search`, `$VOLTMARKT_SEARCH`) | What |
|---|---|
| `hybrid` (default) | dense + sparse |
| `hybrid-rerank` | dense + sparse + reranker |
| `dense`, `dense-rerank` | dense only, with or without reranker |
| `keyword` | the original keyword stand-in, no models (unit tests use it) |

Benchmark on the author's CPU (51 queries, `python -m eval.retrieval_bench`):

| Mode | doc@3 | section@3 | MRR | p50 per search |
|---|---|---|---|---|
| keyword | 0.902 | 0.680 | 0.892 | 1 ms |
| dense | 0.980 | 0.960 | 0.958 | 29 ms |
| hybrid (default) | 0.980 | 0.920 | 0.971 | 33 ms |
| dense-rerank | 1.000 | 1.000 | 0.990 | 6.1 s |
| hybrid-rerank | 1.000 | 1.000 | 0.990 | 6.5 s |

The reranker gets every query right but takes ~200x longer on CPU, on every search of every email,
so `hybrid` is the default. With only 51 queries, one query is 2 points: the gap is small.

Both runners take `--search`, and each run's `config.json` records it. `--resume` keeps the mode a
run started with (runs from before this step count as `keyword`), and `eval.score compare` warns
when two runs used different retrievers. Other models: `VOLTMARKT_EMBED_MODEL`, `VOLTMARKT_RERANK_MODEL`
(any fastembed model name).
