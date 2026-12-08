"""Run the single-agent baseline on the dev emails and save its predictions.

    python -m src.baseline.run                              # all 30 dev emails, provider from .env
    python -m src.baseline.run --ids em-013,em-014          # a few emails
    python -m src.baseline.run --small                      # Groq gpt-oss-20b, for iterating only
    python -m src.baseline.run --resume <run>               # continue a run stopped by the quota
    python -m src.baseline.run --provider bedrock --repeat 3

Writes eval/runs/<run_name>/:
    predictions.jsonl   one src.schemas.AgentOutput per email (what eval scores against gold)
    traces.jsonl        the full message history per email, for debugging
    config.json         provider, model, temperature, split, email ids, git commit
    shop.db             the fresh copy of the shop database this run wrote tickets into

Gold labels are never read here. The test split needs --final and is for the one final run.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from src.baseline.agent import DEFAULT_MAX_TURNS, build_graph, run_email
from src.llm import load_env, make_chat_model, quota_error_in, set_verbose
from src.runs import ROOT, add_common_args, git_commit as _git_commit, header, plan_runs, stop_message
from src.runs import summary as _summary, where
from src.tools.client import connect_shop

SEED_DB = ROOT / "data" / "shop" / "voltmarkt.db"
RUNS_DIR = ROOT / "eval" / "runs"
_current: list[Path] = []          # run folders touched, for the stop message


async def run(args: argparse.Namespace) -> Path:
    cfg, slots = plan_runs(args, system="single_agent", prefix="baseline", runs_dir=RUNS_DIR,
                           seed_db=SEED_DB, extra_config={"max_turns": args.max_turns})
    llm = make_chat_model(cfg)
    last_dir = None
    for slot in slots:
        run_dir = slot.run_dir
        _current.append(run_dir)
        print(header(slot, f"{cfg.provider}:{cfg.model}"))
        outputs = []
        mode = "a" if slot.resumed else "w"
        total = slot.done + len(slot.emails)
        async with connect_shop(run_dir / "shop.db", in_process=args.in_process,
                                search=slot.config["search"]) as shop:
            graph = build_graph(llm, shop, max_turns=args.max_turns)
            with (run_dir / "predictions.jsonl").open(mode, encoding="utf-8") as pred_f, \
                 (run_dir / "traces.jsonl").open(mode, encoding="utf-8") as trace_f:
                for i, email in enumerate(slot.emails, slot.done + 1):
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
                    print(f"  {i:>3}/{total} {email['id']}  {status:<32} tools: {calls}  "
                          f"({u.service_latency_s:.1f}s{waited}, {u.input_tokens + u.output_tokens} tok)")
        _summary(outputs)
        print(f"  -> {where(run_dir)}")
        last_dir = run_dir
    return last_dir


def main(argv=None) -> None:
    load_env()
    ap = argparse.ArgumentParser(description="Run the single-agent baseline")
    add_common_args(ap)
    ap.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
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
        print(stop_message(_current, e), file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
