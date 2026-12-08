"""What both runners share: CLI options, run folders, resuming, the summary.

A run folder ``eval/runs/<name>/`` holds config.json, predictions.jsonl, traces.jsonl and
shop.db. ``--resume <run>`` continues a run that stopped (e.g. at the provider's daily quota):
same provider, model, split and emails as saved in its config.json, same shop.db, and the
emails already in predictions.jsonl are skipped.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from src.emails import load_emails
from src.llm import DEFAULT_MODELS, SMALL_MODELS, LLMConfig
from src.tools.retrieval import DEFAULT_SEARCH, SEARCH_ENV_VAR, SEARCH_MODES

ROOT = Path(__file__).resolve().parents[1]


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


def add_common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--final", action="store_true", help="Allow the held-out test split (final run only)")
    ap.add_argument("--provider", choices=sorted(DEFAULT_MODELS), help="Default: $LLM_PROVIDER or groq")
    ap.add_argument("--model", help="Default: $LLM_MODEL or the provider's default")
    ap.add_argument("--small", action="store_true",
                    help="Use the provider's small model (Groq: openai/gpt-oss-20b, own daily quota). "
                         "For iterating only; compare systems on the same model")
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--ids", help="Comma-separated email ids")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--repeat", type=int, default=1, help="Independent runs (the plan uses 3)")
    ap.add_argument("--run-name")
    ap.add_argument("--resume", metavar="RUN",
                    help="Continue a stopped run (eval/runs/<name> or just <name>): skips emails it "
                         "already has, keeps its provider, model, split, emails and shop.db")
    ap.add_argument("--in-process", action="store_true", help="MCP server in-process instead of stdio")
    ap.add_argument("--search", choices=SEARCH_MODES,
                    help=f"search_docs retriever (default: ${SEARCH_ENV_VAR} or {DEFAULT_SEARCH}). "
                         "A resumed run keeps the one it started with")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="Print each step: MCP start, every model call and tool call, with timings")


@dataclass
class RunSlot:
    run_dir: Path
    emails: list[dict]            # still to do
    done: int                     # already predicted (resume)
    config: dict[str, Any]
    resumed: bool = False
    skipped: list[str] = field(default_factory=list)


def _select(emails: list[dict], ids: Optional[list[str]], split: str, limit: Optional[int]) -> list[dict]:
    if ids:
        missing = set(ids) - {e["id"] for e in emails}
        if missing:
            raise SystemExit(f"Not in the {split} split: {sorted(missing)}")
        order = {i: n for n, i in enumerate(ids)}
        emails = sorted((e for e in emails if e["id"] in order), key=lambda e: order[e["id"]])
    return emails[:limit] if limit else emails


def _find_run(path: str, runs_dir: Path) -> Path:
    for cand in (Path(path), runs_dir / path, ROOT / path):
        if (cand / "config.json").is_file():
            return cand
    raise SystemExit(f"--resume: no run folder with config.json at {path!r}")


def _model_tag(cfg: LLMConfig) -> str:
    return "" if cfg.model == DEFAULT_MODELS[cfg.provider] else "-" + cfg.model.split("/")[-1].split(":")[0]


def plan_runs(args: argparse.Namespace, *, system: str, prefix: str, runs_dir: Path, seed_db: Path,
              extra_config: dict[str, Any]) -> tuple[LLMConfig, list[RunSlot]]:
    """Resolve the model and the run folders (new or resumed) for this invocation."""
    from src.tools.shop import ShopDB

    if not seed_db.is_file():
        raise SystemExit(f"{seed_db} not found. Build it first: python data/shop/seed_shop.py")
    if getattr(args, "resume", None):
        run_dir = _find_run(args.resume, runs_dir)
        saved = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if saved.get("system") != system:
            raise SystemExit(f"--resume: {run_dir.name} is a {saved.get('system')} run, not {system}")
        for opt, key in (("provider", "provider"), ("model", "model"), ("temperature", "temperature")):
            given = getattr(args, opt)
            if given is not None and given != saved.get(key):
                raise SystemExit(f"--resume: the run used {key}={saved.get(key)!r}; got {given!r}. "
                                 f"A run must not mix models.")
        if getattr(args, "small", False) and saved.get("model") != SMALL_MODELS.get(saved.get("provider")):
            raise SystemExit("--resume: --small does not match the saved model")
        # Runs from before the Qdrant step have no "search" key: they used the keyword stand-in.
        saved_search = saved.get("search", "keyword")
        if getattr(args, "search", None) and args.search != saved_search:
            raise SystemExit(f"--resume: the run used search={saved_search!r}; got {args.search!r}. "
                             f"A run must not mix retrievers.")
        saved["search"] = saved_search
        if args.repeat != 1:
            raise SystemExit("--resume continues one run folder; resume each -rN folder separately")
        cfg = LLMConfig.from_env(saved["provider"], saved["model"], saved.get("temperature"))
        split = saved.get("split", "dev")
        if split == "test" and not args.final:
            raise SystemExit("--resume: this is a test-split run; add --final")
        emails = _select(load_emails(split, allow_test=split == "test"),
                         saved.get("email_ids") or ([i.strip() for i in args.ids.split(",")] if args.ids else None),
                         split, None if saved.get("email_ids") else args.limit)
        pred = run_dir / "predictions.jsonl"
        done_ids = set()
        if pred.is_file():
            raw = pred.read_text(encoding="utf-8")
            if raw and not raw.endswith("\n"):       # cut off mid-line: drop the partial record
                raw = raw[: raw.rfind("\n") + 1]
                pred.write_text(raw, encoding="utf-8")
            done_ids = {json.loads(line)["email_id"] for line in raw.splitlines() if line.strip()}
        if not (run_dir / "shop.db").is_file():
            ShopDB.fresh_copy(seed_db, run_dir / "shop.db")
        saved.setdefault("resumed_at", []).append(datetime.now().isoformat(timespec="seconds"))
        saved.setdefault("git_commits", [saved.get("git_commit")]).append(git_commit())
        (run_dir / "config.json").write_text(json.dumps(saved, indent=2), encoding="utf-8")
        todo = [e for e in emails if e["id"] not in done_ids]
        return cfg, [RunSlot(run_dir, todo, len(emails) - len(todo), saved, resumed=True)]

    model = args.model
    if getattr(args, "small", False):
        provider = (args.provider or __import__("os").environ.get("LLM_PROVIDER") or "groq").lower()
        if provider not in SMALL_MODELS:
            raise SystemExit(f"--small: no small model set for {provider}")
        if model and model != SMALL_MODELS[provider]:
            raise SystemExit("--small and --model disagree")
        model = SMALL_MODELS[provider]
    cfg = LLMConfig.from_env(args.provider, model, args.temperature)
    emails = _select(load_emails(args.split, allow_test=args.final),
                     [i.strip() for i in args.ids.split(",") if i.strip()] if args.ids else None,
                     args.split, args.limit)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base = args.run_name or f"{prefix}-{cfg.provider}{_model_tag(cfg)}-{args.split}-{stamp}"
    slots = []
    for rep in range(1, args.repeat + 1):
        run_dir = runs_dir / (base if args.repeat == 1 else f"{base}-r{rep}")
        if (run_dir / "predictions.jsonl").is_file() and (run_dir / "predictions.jsonl").stat().st_size:
            raise SystemExit(f"{run_dir} already has predictions. Use --resume {run_dir.name} to continue it.")
        run_dir.mkdir(parents=True, exist_ok=True)
        ShopDB.fresh_copy(seed_db, run_dir / "shop.db")  # tickets of this run only
        config = {"system": system, "provider": cfg.provider, "model": cfg.model,
                  "temperature": cfg.temperature, "reasoning_effort": cfg.reasoning_effort,
                  "split": args.split, "n_emails": len(emails), "email_ids": [e["id"] for e in emails],
                  "repeat": rep, **extra_config,
                  "mcp_transport": "in_process" if args.in_process else "stdio",
                  "search": search_mode(args),
                  "git_commit": git_commit(), "started_at": datetime.now().isoformat(timespec="seconds")}
        (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        slots.append(RunSlot(run_dir, emails, 0, config))
    return cfg, slots


def search_mode(args: argparse.Namespace) -> str:
    return (getattr(args, "search", None) or __import__("os").environ.get(SEARCH_ENV_VAR)
            or DEFAULT_SEARCH).strip().lower()


def header(slot: RunSlot, label: str) -> str:
    total = slot.done + len(slot.emails)
    if slot.resumed:
        return (f"[{slot.run_dir.name}] resuming {label}: {slot.done}/{total} done, "
                f"{len(slot.emails)} to go")
    return f"[{slot.run_dir.name}] {label} on {total} {slot.config['split']} emails"


def where(run_dir: Path) -> str:
    return str(run_dir.relative_to(ROOT) if run_dir.is_relative_to(ROOT) else run_dir)


def pct(values: list[float], q: float) -> float:
    values = sorted(values)
    if not values:
        return 0.0
    return values[min(len(values) - 1, round(q * (len(values) - 1)))]


def summary(outputs) -> None:
    n = len(outputs) or 1
    service = [o.usage.service_latency_s for o in outputs]
    wall = [o.usage.latency_s for o in outputs]
    print("  intents:", dict(Counter(o.intent for o in outputs)))
    print(f"  errors: {sum(1 for o in outputs if o.error)}, tickets: {sum(len(o.tickets) for o in outputs)}, "
          f"tool calls: {sum(len(o.tool_calls) for o in outputs)} "
          f"({sum(1 for o in outputs for c in o.tool_calls if not c.ok)} failed)")
    print(f"  tokens/email: {sum(o.usage.input_tokens + o.usage.output_tokens for o in outputs) / n:.0f}")
    print(f"  latency without waiting: p50 {pct(service, .5):.1f}s, p95 {pct(service, .95):.1f}s  "
          f"(wall clock p50 {pct(wall, .5):.1f}s, p95 {pct(wall, .95):.1f}s)")
    print(f"  rate limits: {sum(o.usage.rate_limited for o in outputs)} retries, "
          f"{sum(o.usage.wait_s for o in outputs):.0f}s waiting in total")


def stop_message(run_dirs: list[Path], err: Exception) -> str:
    last = run_dirs[-1].name if run_dirs else "<run>"
    return (f"\nSTOPPED: {err}\nPredictions so far are saved. Score them now with:\n"
            f"  python -m eval.score eval/runs/{last} --partial\n"
            f"Continue later (e.g. tomorrow, when the daily quota resets) with:\n"
            f"  --resume {last}")
