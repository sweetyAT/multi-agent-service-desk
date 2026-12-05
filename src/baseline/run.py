"""Run the single-agent baseline on the dev emails and save its predictions.

    python -m src.baseline.run                              # all 30 dev emails, provider from .env
    python -m src.baseline.run --ids em-013,em-014          # a few emails
    python -m src.baseline.run --provider bedrock --repeat 3

Writes eval/runs/<run_name>/:
    predictions.jsonl   one src.schemas.AgentOutput per email (what eval scores against gold)
    traces.jsonl        the full message history per email, for debugging
    config.json         provider, model, temperature, split, git commit
    shop.db             the fresh copy of the shop database this run wrote tickets into

Gold labels are never read here. The test split needs --final and is for the one final run.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from src.baseline.agent import DEFAULT_MAX_TURNS, build_graph, run_email
from src.emails import load_emails
from src.llm import LLMConfig, load_env, make_chat_model, quota_error_in, set_verbose
from src.tools.client import connect_shop

ROOT = Path(__file__).resolve().parents[2]
SEED_DB = ROOT / "data" / "shop" / "voltmarkt.db"
RUNS_DIR = ROOT / "eval" / "runs"


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


async def run(args: argparse.Namespace) -> Path:
    cfg = LLMConfig.from_env(args.provider, args.model, args.temperature)
    llm = make_chat_model(cfg)
    emails = load_emails(args.split, allow_test=args.final)
    if args.ids:
        wanted = [i.strip() for i in args.ids.split(",") if i.strip()]
        missing = set(wanted) - {e["id"] for e in emails}
        if missing:
            raise SystemExit(f"Not in the {args.split} split: {sorted(missing)}")
        emails = [e for e in emails if e["id"] in wanted]
    if args.limit:
        emails = emails[: args.limit]
    if not SEED_DB.is_file():
        raise SystemExit(f"{SEED_DB} not found. Build it first: python data/shop/seed_shop.py")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base = args.run_name or f"baseline-{cfg.provider}-{args.split}-{stamp}"
    last_dir = None
    for rep in range(1, args.repeat + 1):
        run_dir = RUNS_DIR / (base if args.repeat == 1 else f"{base}-r{rep}")
        run_dir.mkdir(parents=True, exist_ok=True)
        from src.tools.shop import ShopDB

        db = ShopDB.fresh_copy(SEED_DB, run_dir / "shop.db")  # tickets of this run only
        (run_dir / "config.json").write_text(json.dumps({
            "system": "single_agent", "provider": cfg.provider, "model": cfg.model,
            "temperature": cfg.temperature, "reasoning_effort": cfg.reasoning_effort,
            "split": args.split, "n_emails": len(emails), "repeat": rep,
            "max_turns": args.max_turns, "mcp_transport": "in_process" if args.in_process else "stdio",
            "git_commit": _git_commit(), "started_at": datetime.now().isoformat(timespec="seconds"),
        }, indent=2), encoding="utf-8")

        print(f"[{run_dir.name}] {cfg.provider}:{cfg.model} on {len(emails)} {args.split} emails")
        outputs = []
        async with connect_shop(db, in_process=args.in_process) as shop:
            graph = build_graph(llm, shop, max_turns=args.max_turns)
            with (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as pred_f, \
                 (run_dir / "traces.jsonl").open("w", encoding="utf-8") as trace_f:
                for i, email in enumerate(emails, 1):
                    out, trace = await run_email(email, graph, provider=cfg.provider, model=cfg.model,
                                                 max_turns=args.max_turns)
                    outputs.append(out)
                    pred_f.write(out.model_dump_json() + "\n")
                    trace_f.write(json.dumps({"email_id": email["id"], "messages": trace},
                                             ensure_ascii=False) + "\n")
                    pred_f.flush(); trace_f.flush()
                    calls = ", ".join(f"{c.tool}{'' if c.ok else '!'}" for c in out.tool_calls) or "-"
                    status = f"ERROR {out.error}" if out.error else f"{out.intent}/{out.action}"
                    u = out.usage
                    waited = f", waited {u.wait_s:.1f}s/{u.retries} retries" if u.retries else ""
                    print(f"  {i:>3}/{len(emails)} {email['id']}  {status:<32} tools: {calls}  "
                          f"({u.service_latency_s:.1f}s{waited}, {u.input_tokens + u.output_tokens} tok)")
        _summary(outputs)
        print(f"  -> {run_dir.relative_to(ROOT)}")
        last_dir = run_dir
    return last_dir


def _pct(values: list[float], q: float) -> float:
    values = sorted(values)
    if not values:
        return 0.0
    return values[min(len(values) - 1, round(q * (len(values) - 1)))]


def _summary(outputs) -> None:
    n = len(outputs) or 1
    service = [o.usage.service_latency_s for o in outputs]
    wall = [o.usage.latency_s for o in outputs]
    print("  intents:", dict(Counter(o.intent for o in outputs)))
    print(f"  errors: {sum(1 for o in outputs if o.error)}, tickets: {sum(len(o.tickets) for o in outputs)}, "
          f"tool calls: {sum(len(o.tool_calls) for o in outputs)} "
          f"({sum(1 for o in outputs for c in o.tool_calls if not c.ok)} failed)")
    print(f"  tokens/email: {sum(o.usage.input_tokens + o.usage.output_tokens for o in outputs) / n:.0f}")
    print(f"  latency without waiting: p50 {_pct(service, .5):.1f}s, p95 {_pct(service, .95):.1f}s  "
          f"(wall clock p50 {_pct(wall, .5):.1f}s, p95 {_pct(wall, .95):.1f}s)")
    print(f"  rate limits: {sum(o.usage.rate_limited for o in outputs)} retries, "
          f"{sum(o.usage.wait_s for o in outputs):.0f}s waiting in total")


def main(argv=None) -> None:
    load_env()
    ap = argparse.ArgumentParser(description="Run the single-agent baseline")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--final", action="store_true", help="Allow the held-out test split (final run only)")
    ap.add_argument("--provider", choices=["groq", "bedrock"], help="Default: $LLM_PROVIDER or groq")
    ap.add_argument("--model", help="Default: $LLM_MODEL or the provider's default")
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--ids", help="Comma-separated email ids")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--repeat", type=int, default=1, help="Independent runs (the plan uses 3)")
    ap.add_argument("--run-name")
    ap.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    ap.add_argument("--in-process", action="store_true", help="MCP server in-process instead of stdio")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="Print each step: MCP start, every model call and tool call, with timings")
    args = ap.parse_args(argv)
    set_verbose(args.verbose)
    if args.split == "test" and not args.final:
        ap.error("the test split is held out; add --final only for the final evaluation")
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        asyncio.run(run(args))
    except BaseException as exc:  # noqa: BLE001 - re-raised unless it is a quota stop
        e = quota_error_in(exc)
        if e is None:
            raise
        print(f"\nSTOPPED: {e}\nPredictions so far are saved; score them with: "
              f"python -m eval.score <run> --partial", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
