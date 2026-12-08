"""Retrieval benchmark for search_docs: compares the search modes on labelled queries.

    python -m eval.retrieval_bench                                   # all modes
    python -m eval.retrieval_bench --modes keyword hybrid-rerank     # some modes

Query sets (no test-split emails are ever used, so the held-out set stays untouched):
  * eval/retrieval/queries.jsonl: 46 hand-written questions (DE and EN, many in different
    words than the docs), each with the document(s) and, where it matters, the section(s)
    that answer it. Alternatives are separated by "|".
  * the product questions of the dev split (subject + body as the query, gold product_sku).

Metrics: doc@1 and doc@3 (a right document in the top 1 / 3), section@3 (the right section
in the top 3, for queries with a labelled section), MRR@10 (by document), p50 latency.
Writes eval/results/retrieval/summary.csv and one per_query.csv per run.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

from src.tools.retrieval import SEARCH_MODES, make_retriever

ROOT = Path(__file__).resolve().parents[1]
QUERIES = ROOT / "eval" / "retrieval" / "queries.jsonl"
DEV_EMAILS = ROOT / "data" / "emails" / "dev.jsonl"
DEV_GOLD = ROOT / "data" / "emails" / "gold" / "dev.jsonl"
OUT_DIR = ROOT / "eval" / "results" / "retrieval"


def load_queries() -> list[dict]:
    qs = [json.loads(line) for line in QUERIES.read_text(encoding="utf-8").splitlines() if line.strip()]
    for q in qs:
        q["set"] = "handwritten"
    if DEV_GOLD.is_file():  # dev split only; the test split is never read here
        gold = {g["id"]: g for g in map(json.loads, DEV_GOLD.read_text(encoding="utf-8").splitlines())}
        for e in map(json.loads, DEV_EMAILS.read_text(encoding="utf-8").splitlines()):
            g = gold.get(e["id"], {})
            if g.get("scenario") == "product_question" and g.get("product_sku"):
                qs.append({"id": e["id"], "lang": g["language"], "set": "dev_emails",
                           "query": f"{e['subject']}\n{e['body']}", "source": f"products/{g['product_sku']}"})
    return qs


def _match(value: str, alternatives: str) -> bool:
    return any(value.startswith(a) for a in alternatives.split("|"))


def judge(q: dict, hits: list[tuple[float, dict]]) -> dict:
    docs = [c["source"] for _, c in hits]
    rank = next((i for i, d in enumerate(docs, 1) if _match(d, q["source"])), None)
    row = {"doc@1": float(rank == 1), "doc@3": float(rank is not None and rank <= 3),
           "mrr": 1 / rank if rank else 0.0, "rank": rank or ""}
    if q.get("section"):
        row["section@3"] = float(any(_match(c["source"], q["source"]) and
                                     c["section"] in q["section"].split("|") for _, c in hits[:3]))
    return row


def run_mode(mode: str, queries: list[dict]) -> tuple[dict, list[dict]]:
    r = make_retriever(mode)
    t0 = time.perf_counter()
    r.warm_up()
    warm = time.perf_counter() - t0
    rows = []
    for q in queries:
        t = time.perf_counter()
        hits = r.search(q["query"], 10)
        ms = (time.perf_counter() - t) * 1000
        rows.append({"mode": mode, "id": q["id"], "set": q["set"], "lang": q["lang"],
                     **judge(q, hits), "ms": round(ms, 1),
                     "top3": " ; ".join(f"{c['source']}#{c['section']}" for _, c in hits[:3])})
    summary = {"mode": mode, "warm_up_s": round(warm, 1)}
    for name, sel in (("all", lambda x: True), ("de", lambda x: x["lang"] == "de"),
                      ("en", lambda x: x["lang"] == "en"), ("dev_emails", lambda x: x["set"] == "dev_emails")):
        part = [x for x in rows if sel(x)]
        if not part:
            continue
        for k in ("doc@1", "doc@3", "section@3", "mrr"):
            vals = [x[k] for x in part if k in x]
            if vals and (name == "all" or k in ("doc@3", "mrr")):
                summary[f"{k} {name}" if name != "all" else k] = round(sum(vals) / len(vals), 3)
    summary["p50 ms"] = round(statistics.median(x["ms"] for x in rows), 1)
    summary["n"] = len(rows)
    return summary, rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--modes", nargs="+", choices=SEARCH_MODES,
                    default=["keyword", "dense", "hybrid", "dense-rerank", "hybrid-rerank"])
    ap.add_argument("--show-misses", action="store_true", help="Print the queries a mode got wrong")
    args = ap.parse_args(argv)
    queries = load_queries()
    summaries, all_rows = [], []
    for mode in args.modes:
        s, rows = run_mode(mode, queries)
        summaries.append(s)
        all_rows += rows
        print(f"{mode:14s} doc@1 {s['doc@1']:.3f}  doc@3 {s['doc@3']:.3f}  section@3 {s['section@3']:.3f}  "
              f"MRR {s['mrr']:.3f}  (de {s['doc@3 de']:.3f} / en {s['doc@3 en']:.3f} doc@3)  "
              f"p50 {s['p50 ms']:.0f} ms", flush=True)
        if args.show_misses:
            for x in rows:
                if not x["doc@3"] or x.get("section@3") == 0.0:
                    q = next(q for q in queries if q["id"] == x["id"])
                    print(f"    miss {x['id']} [{x['lang']}] {q['query'][:70]!r}\n         -> {x['top3']}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for s in summaries for k in s))
    with (OUT_DIR / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(summaries)
    keys = list(dict.fromkeys(k for r in all_rows for k in r))
    with (OUT_DIR / "per_query.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nWrote {OUT_DIR.relative_to(ROOT)}/summary.csv and per_query.csv")


if __name__ == "__main__":
    main()
