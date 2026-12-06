"""Run folders: --resume after a quota stop, --small, refusing to mix models."""

import argparse
import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

import src.baseline.run as base_run
import src.agents.run as multi_run
from src.llm import QuotaExhaustedError, quota_error_in
from src.runs import add_common_args

ROOT = Path(__file__).resolve().parents[1]


class Scripted:
    """Pops responses; an exception in the list is raised (e.g. the daily quota)."""

    def __init__(self, items):
        self.items = list(items)

    def bind_tools(self, tools, **kw):
        return self

    async def ainvoke(self, messages):
        item = self.items.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def ai(name, args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": "c1"}],
                     usage_metadata={"input_tokens": 10, "output_tokens": 1, "total_tokens": 11})


SUBMIT_013 = ai("submit_answer", {"intent": "order_status", "action": "reply", "language": "de",
                                  "draft_reply": "x", "internal_note": "y"})
SUBMIT_014 = ai("submit_answer", {"intent": "out_of_scope", "action": "refuse", "language": "de",
                                  "internal_note": "spam"})
QUOTA = QuotaExhaustedError("Provider quota reached (429: tokens per day)")


@pytest.fixture()
def env(tmp_path, monkeypatch):
    out = tmp_path / "shop"
    subprocess.run([sys.executable, str(ROOT / "data" / "shop" / "seed_shop.py"), "--out-dir", str(out),
                    "--seed", "42"], check=True, capture_output=True)
    for mod in (base_run, multi_run):
        monkeypatch.setattr(mod, "RUNS_DIR", tmp_path / "runs")
        monkeypatch.setattr(mod, "SEED_DB", out / "voltmarkt.db")
    monkeypatch.setenv("GROQ_API_KEY", "unused")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    return tmp_path / "runs"


def args_for(argv, extra=None):
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--max-turns", type=int, default=10)
    ap.add_argument("--max-revisions", type=int, default=1)
    return ap.parse_args(argv + ["--in-process"])


def preds(run_dir):
    return [json.loads(l)["email_id"] for l in (run_dir / "predictions.jsonl").read_text().splitlines()]


def test_resume_after_quota_stop(env, monkeypatch):
    monkeypatch.setattr(base_run, "make_chat_model",
                        lambda cfg: Scripted([ai("lookup_order", {"order_id": 10483}), SUBMIT_013, QUOTA]))
    with pytest.raises(BaseException) as exc:
        asyncio.run(base_run.run(args_for(["--ids", "em-013,em-014", "--run-name", "b1"])))
    assert quota_error_in(exc.value) is not None
    assert preds(env / "b1") == ["em-013"]

    monkeypatch.setattr(base_run, "make_chat_model", lambda cfg: Scripted([SUBMIT_014]))
    asyncio.run(base_run.run(args_for(["--resume", "b1"])))
    assert preds(env / "b1") == ["em-013", "em-014"]
    cfg = json.loads((env / "b1" / "config.json").read_text())
    assert len(cfg["resumed_at"]) == 1 and cfg["email_ids"] == ["em-013", "em-014"]
    assert len((env / "b1" / "traces.jsonl").read_text().splitlines()) == 2

    # nothing left: resuming again is a no-op
    monkeypatch.setattr(base_run, "make_chat_model", lambda cfg: Scripted([]))
    asyncio.run(base_run.run(args_for(["--resume", str(env / "b1")])))
    assert preds(env / "b1") == ["em-013", "em-014"]


def test_resume_refuses_another_model_or_system(env, monkeypatch):
    monkeypatch.setattr(base_run, "make_chat_model", lambda cfg: Scripted([SUBMIT_014]))
    asyncio.run(base_run.run(args_for(["--ids", "em-014", "--run-name", "b2"])))
    with pytest.raises(SystemExit, match="must not mix models"):
        asyncio.run(base_run.run(args_for(["--resume", "b2", "--model", "openai/gpt-oss-20b"])))
    with pytest.raises(SystemExit, match="single_agent run"):
        asyncio.run(multi_run.run(args_for(["--resume", "b2"])))
    with pytest.raises(SystemExit, match="--resume b2"):
        asyncio.run(base_run.run(args_for(["--ids", "em-014", "--run-name", "b2"])))


def test_partial_last_line_is_dropped_on_resume(env, monkeypatch):
    monkeypatch.setattr(base_run, "make_chat_model", lambda cfg: Scripted([SUBMIT_014]))
    asyncio.run(base_run.run(args_for(["--ids", "em-014,em-013", "--run-name", "b3", "--limit", "1"])))
    p = env / "b3" / "predictions.jsonl"
    cfg = json.loads((env / "b3" / "config.json").read_text())
    cfg["email_ids"] = ["em-014", "em-013"]
    (env / "b3" / "config.json").write_text(json.dumps(cfg))
    p.write_text(p.read_text() + '{"email_id": "em-013", "sys')       # crash mid-write
    monkeypatch.setattr(base_run, "make_chat_model",
                        lambda cfg: Scripted([ai("lookup_order", {"order_id": 10483}), SUBMIT_013]))
    asyncio.run(base_run.run(args_for(["--resume", "b3"])))
    assert preds(env / "b3") == ["em-014", "em-013"]


def test_small_model_is_named_and_recorded(env, monkeypatch):
    seen = {}

    def make(cfg):
        seen["model"] = cfg.model
        return Scripted([ai("route_email", {"intent": "out_of_scope", "action": "refuse", "language": "de",
                                            "needs_docs": False, "task": "spam"}),
                         ai("submit_review", {"verdict": "approve", "internal_note": "ok"})])
    monkeypatch.setattr(multi_run, "make_chat_model", make)
    run_dir = asyncio.run(multi_run.run(args_for(["--ids", "em-014", "--small"])))
    assert seen["model"] == "openai/gpt-oss-20b"
    assert "-groq-gpt-oss-20b-dev-" in run_dir.name
    assert json.loads((run_dir / "config.json").read_text())["model"] == "openai/gpt-oss-20b"


def test_multi_agent_resume(env, monkeypatch):
    route = lambda i, a: ai("route_email", {"intent": i, "action": a, "language": "de", "needs_docs": False,
                                            "task": "t"})
    review = ai("submit_review", {"verdict": "approve", "internal_note": "ok"})
    monkeypatch.setattr(multi_run, "make_chat_model",
                        lambda cfg: Scripted([route("out_of_scope", "refuse"), review, QUOTA]))
    with pytest.raises(BaseException):
        asyncio.run(multi_run.run(args_for(["--ids", "em-014,em-013", "--run-name", "m1"])))
    monkeypatch.setattr(multi_run, "make_chat_model", lambda cfg: Scripted([
        route("order_status", "reply"), ai("lookup_order", {"order_id": 10483}),
        ai("submit_draft", {"draft_reply": "x", "internal_note": "y"}), review]))
    asyncio.run(multi_run.run(args_for(["--resume", "m1"])))
    assert preds(env / "m1") == ["em-014", "em-013"]
