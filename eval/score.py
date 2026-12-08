"""Score runs against the gold labels, compare two systems, aggregate repeated runs.

    python -m eval.score eval/runs/<name>                 # one run
    python -m eval.score eval/runs/<name> --partial       # run still in progress
    python -m eval.score eval/runs/<stem>                 # <stem>-r1, -r2, -r3: mean and sd
    python -m eval.score eval/runs/a eval/runs/b eval/runs/c   # same, listed explicitly
    python -m eval.score compare eval/runs/<A> eval/runs/<B>   # paired, with McNemar

Prints tables (overall, German, English) and writes CSVs to eval/results/<name>/:
per_email.csv, summary.csv (metric x slice, incl. per intent) and failures.csv;
aggregate.csv for repeats; compare_<A>_vs_<B>.csv for a comparison.
Standard library only. Gold for the split named in each run's config.json.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

from eval.metrics import (FAILURE_ORDER, GOLD_DIR, METRICS, RESULTS_DIR, aggregate, failure_counts,
                          fmt, majority, mcnemar, resolve_runs, score_run, slices, summarize, table,
                          write_csv)

HEADLINE = ["task_success", "intent_acc", "tool_call_acc", "ticket_acc", "extraction_f1",
            "safety_acc", "fact_coverage", "tokens_per_email", "usd_per_email", "p50_s", "p95_s"]
KIND = {k: kind for k, _, kind in METRICS}
LABEL = {k: label for k, label, _ in METRICS}


def _score(run: Path, args) -> dict[str, Any]:
    cfg, rows, warnings = score_run(run, gold_dir=args.gold_dir, partial=args.partial,
                                    price_in=args.price_in, price_out=args.price_out)
    for w in warnings:
        print(f"  ! {run.name}: {w}", file=sys.stderr)
    sl = slices(rows, by_intent=True)
    return {"run": run, "cfg": cfg, "rows": rows,
            "summary": {name: summarize(r) for name, r in sl.items()}, "slices": sl}


def _save_run(res: dict[str, Any], out_root: Path) -> Path:
    out = out_root / res["run"].name
    write_csv(out / "per_email.csv", res["rows"])
    write_csv(out / "summary.csv", (
        {"metric": k, **{name: s[k] for name, s in res["summary"].items()}} for k, _, _ in METRICS))
    write_csv(out / "failures.csv", (
        {"failure": f,
         **{f"{name}_primary": failure_counts(r)[f] for name, r in res["slices"].items()
            if name in ("all", "de", "en")},
         **{f"{name}_any": failure_counts(r, primary=False)[f] for name, r in res["slices"].items()
            if name in ("all", "de", "en")}}
        for f in FAILURE_ORDER))
    return out


def _print_run(res: dict[str, Any]) -> None:
    cfg, s = res["cfg"], res["summary"]
    print(f"\n== {res['run'].name}  ({cfg.get('system', '?')}, {cfg.get('provider', '?')}:"
          f"{cfg.get('model', '?')}, {cfg.get('split', '?')} split, search {cfg.get('search', 'keyword')})")
    print(table(["metric", "all", "de", "en"],
                [[label, *(fmt(s[c][k], kind) for c in ("all", "de", "en"))] for k, label, kind in METRICS]))
    fa, fde, fen = (failure_counts(res["slices"][c]) for c in ("all", "de", "en"))
    body = [[f, str(fa[f]), str(fde[f]), str(fen[f])] for f in FAILURE_ORDER if fa[f]]
    print("\nPrimary failure per email (first thing that went wrong):")
    print(table(["failure", "all", "de", "en"], body) if body else "  none")
    intents = [k for k in s if k not in ("all", "de", "en")]
    print("\nBy intent:")
    print(table(["intent", "n", "task", "intent", "tools", "ticket", "facts"],
                [[i, fmt(s[i]["n"], "int"), *(fmt(s[i][k], "pct") for k in
                  ("task_success", "intent_acc", "tool_call_acc", "ticket_acc", "fact_coverage"))]
                 for i in intents]))


def _print_aggregate(name: str, results: list[dict[str, Any]], out_root: Path) -> None:
    print(f"\n== {name}: {len(results)} repeated runs, mean ± sd (min-max)")
    rows_csv, body = [], []
    agg = {c: aggregate([r["summary"][c] for r in results]) for c in ("all", "de", "en")}
    for k, label, kind in METRICS:
        cells = []
        for c in ("all", "de", "en"):
            a = agg[c][k]
            rows_csv.append({"metric": k, "slice": c, **a})
            sd = "" if math.isnan(a["sd"]) else f" ± {fmt(a['sd'], kind).lstrip('$')}"
            cells.append(f"{fmt(a['mean'], kind)}{sd}")
        body.append([label, *cells])
    print(table(["metric", "all", "de", "en"], body))
    path = write_csv(out_root / name / "aggregate.csv", rows_csv)
    print(f"  -> {path}")


def cmd_score(args) -> None:
    for spec in args.runs:
        runs = [r for s in spec for r in resolve_runs(s)] if isinstance(spec, list) else resolve_runs(spec)
        results = []
        for run in runs:
            res = _score(run, args)
            results.append(res)
            _print_run(res)
            print(f"  -> {_save_run(res, args.out)}")
        if len(results) > 1:
            name = Path(spec).name if not isinstance(spec, list) else f"{results[0]['run'].name}+{len(results) - 1}"
            _print_aggregate(name, results, args.out)


def _side(path: str, args) -> tuple[str, list[dict[str, Any]]]:
    runs = resolve_runs(path)
    return Path(path).name, [_score(r, args) for r in runs]


def cmd_compare(args) -> None:
    (na, ra), (nb, rb) = _side(args.a, args), _side(args.b, args)
    splits = {r["cfg"].get("split") for r in ra + rb}
    if len(splits) > 1:
        sys.exit(f"Runs are on different splits: {splits}")
    models = {(r["cfg"].get("provider"), r["cfg"].get("model")) for r in ra + rb}
    if len(models) > 1:
        print(f"  ! WARNING: runs use different models {sorted(map(str, models))}; this is not a fair "
              f"system comparison (cost and latency differ by provider too).", file=sys.stderr)
    searches = {r["cfg"].get("search", "keyword") for r in ra + rb}
    if len(searches) > 1:
        print(f"  ! WARNING: runs use different search_docs retrievers {sorted(searches)}; differences "
              f"may come from retrieval, not from the agent design.", file=sys.stderr)
    print(f"\n== {na} (A, {len(ra)} run{'s' * (len(ra) > 1)}) vs {nb} (B, {len(rb)} run{'s' * (len(rb) > 1)})")
    if len(ra) > 1 or len(rb) > 1:
        print("   metrics are means over repeats; McNemar uses the per-email majority over repeats")
    out_rows, body = [], []
    for c in ("all", "de", "en"):
        sa = aggregate([r["summary"][c] for r in ra])
        sb = aggregate([r["summary"][c] for r in rb])
        for k in HEADLINE:
            a, b = sa[k]["mean"], sb[k]["mean"]
            out_rows.append({"slice": c, "metric": k, "A": a, "B": b, "B_minus_A": b - a,
                             "A_sd": sa[k]["sd"], "B_sd": sb[k]["sd"]})
    for k in HEADLINE:
        cells = []
        for c in ("all", "de", "en"):
            r = next(x for x in out_rows if x["slice"] == c and x["metric"] == k)
            d = r["B_minus_A"]
            delta = "-" if math.isnan(d) else (f"{100 * d:+.1f}pp" if KIND[k] == "pct" else
                                               fmt(d, KIND[k]) if d < 0 else "+" + fmt(d, KIND[k]))
            cells += [fmt(r["A"], KIND[k]), fmt(r["B"], KIND[k]), delta]
        body.append([LABEL[k], *cells])
    print(table(["metric", "all A", "all B", "Δ", "de A", "de B", "Δ", "en A", "en B", "Δ"], body))

    print("\nMcNemar on task success (paired by email):")
    mc_body = []
    for c in ("all", "de", "en"):
        a = majority([r["slices"][c] for r in ra])
        b = majority([r["slices"][c] for r in rb])
        m = mcnemar(a, b)
        out_rows.append({"slice": c, "metric": "mcnemar_task_success", **m})
        mc_body.append([c, str(m["n_paired"]), str(m["both_success"]), str(m["only_a"]),
                        str(m["only_b"]), str(m["neither"]), f"{m['p_exact']:.3f}", f"{m['p_chi2']:.3f}"])
    print(table(["slice", "paired", "both ok", "only A", "only B", "neither", "p exact", "p chi2"],
                mc_body))
    path = write_csv(args.out / f"compare_{na}_vs_{nb}.csv", out_rows)
    print(f"  -> {path}")


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] not in ("compare", "score", "-h", "--help"):
        argv.insert(0, "score")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--partial", action="store_true",
                        help="score only emails that have a prediction (run in progress)")
    common.add_argument("--price-in", type=float, help="USD per 1M input tokens")
    common.add_argument("--price-out", type=float, help="USD per 1M output tokens")
    common.add_argument("--out", type=Path, default=RESULTS_DIR, help="CSV folder (default eval/results)")
    common.add_argument("--gold-dir", type=Path, default=GOLD_DIR, help=argparse.SUPPRESS)

    ap = argparse.ArgumentParser(prog="python -m eval.score", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", parents=[common], help="score runs (repeats are aggregated)")
    s.add_argument("runs", nargs="+", help="run folders, or the stem of <stem>-r1, -r2, ...")
    c = sub.add_parser("compare", parents=[common], help="compare system A with system B")
    c.add_argument("a", help="run folder or repeat stem of system A (e.g. single agent)")
    c.add_argument("b", help="run folder or repeat stem of system B (e.g. multi-agent)")
    args = ap.parse_args(argv)
    if (args.price_in is None) != (args.price_out is None):
        ap.error("give both --price-in and --price-out")

    if args.cmd == "compare":
        cmd_compare(args)
    else:
        # several explicit folders -> one aggregate; a single stem -> its repeats
        args.runs = [args.runs] if len(args.runs) > 1 else args.runs
        cmd_score(args)


if __name__ == "__main__":
    main()
