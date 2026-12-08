"""Run the multi-agent system on the dev emails and save its predictions.

    python -m src.agents.run                              # all 30 dev emails, provider from .env
    python -m src.agents.run --ids em-013,em-001          # a few emails
    python -m src.agents.run --small                      # Groq gpt-oss-20b, for iterating only
    python -m src.agents.run --resume <run>               # continue a run stopped by the quota
    python -m src.agents.run --provider bedrock --repeat 3

Same output as ``src.baseline.run``, so ``python -m eval.score`` and ``compare`` work on both:
eval/runs/<run_name>/ with predictions.jsonl, traces.jsonl (per agent), config.json, shop.db.
The human approval step is approved automatically and recorded in ``human_review``.
Gold labels are never read here. The test split needs --final and is for the one final run.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

from src.graph import MAX_REVISIONS, build_graph, run_email
from src.llm import load_env, make_chat_model, quota_error_in, set_verbose
from src.runs import ROOT, add_common_args, header, plan_runs, stop_message, summary, where
from src.tools.client import connect_shop

SEED_DB = ROOT / "data" / "shop" / "voltmarkt.db"
RUNS_DIR = ROOT / "eval" / "runs"
_current: list[Path] = []


async def run(args: argparse.Namespace) -> Path:
    cfg, slots = plan_runs(args, system="multi_agent", prefix="multi", runs_dir=RUNS_DIR, seed_db=SEED_DB,
                           extra_config={"max_revisions": args.max_revisions,
                                         "human_approval": "auto (evaluation)"})
    llm = make_chat_model(cfg)
    last_dir = None
    for slot in slots:
        run_dir = slot.run_dir
        _current.append(run_dir)
        print(header(slot, f"multi-agent {cfg.provider}:{cfg.model}"))
        outputs = []
        mode = "a" if slot.resumed else "w"
        total = slot.done + len(slot.emails)
        async with connect_shop(run_dir / "shop.db", in_process=args.in_process,
                                search=slot.config["search"]) as shop:
            graph = build_graph(llm, shop, max_revisions=args.max_revisions)
            with (run_dir / "predictions.jsonl").open(mode, encoding="utf-8") as pred_f, \
                 (run_dir / "traces.jsonl").open(mode, encoding="utf-8") as trace_f:
                for i, email in enumerate(slot.emails, slot.done + 1):
                    out, trace = await run_email(email, graph, provider=cfg.provider, model=cfg.model,
                                                 thread_prefix=run_dir.name)
                    outputs.append(out)
                    pred_f.write(out.model_dump_json() + "\n")
                    trace_f.write(json.dumps({"email_id": email["id"], "agents": trace},
                                             ensure_ascii=False, default=str) + "\n")
                    pred_f.flush(); trace_f.flush()
                    path = ">".join(t["agent"].split()[0][:4] for t in trace) or "-"
                    calls = ", ".join(f"{c.tool}{'' if c.ok else '!'}" for c in out.tool_calls) or "-"
                    status = f"ERROR {out.error}" if out.error else f"{out.intent}/{out.action}"
                    u = out.usage
                    waited = f", waited {u.wait_s:.1f}s/{u.retries} retries" if u.retries else ""
                    print(f"  {i:>3}/{total} {email['id']}  {status:<32} {path:<28} tools: {calls}  "
                          f"({u.service_latency_s:.1f}s{waited}, {u.input_tokens + u.output_tokens} tok)")
        summary(outputs)
        reviews = Counter(o.human_review.decision if o.human_review else "none" for o in outputs)
        print(f"  human step: {dict(reviews)} (auto-approved in evaluation runs)")
        print(f"  -> {where(run_dir)}")
        last_dir = run_dir
    return last_dir


def main(argv=None) -> None:
    load_env()
    ap = argparse.ArgumentParser(description="Run the multi-agent system")
    add_common_args(ap)
    ap.add_argument("--max-revisions", type=int, default=MAX_REVISIONS,
                    help="Reviewer -> action revision rounds per email")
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
