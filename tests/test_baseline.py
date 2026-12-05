"""Tests for the single-agent baseline, without any LLM or API key.

A scripted chat model replays fixed tool calls, so these tests check the plumbing:
MCP tool execution, recording of tool calls and tickets, the submit step, error paths,
and that agents can never be fed gold labels or the held-out split.
"""

import asyncio
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from src.baseline.agent import SUBMIT_SPEC, build_graph, run_email
from src.baseline.prompt import SYSTEM_PROMPT
from src.emails import GoldLeakError, attachment_texts, load_emails, render_email
from src.llm import LLMConfig, load_env
from src.schemas import AgentOutput
from src.tools.client import connect_shop
from src.tools.shop import ShopDB

ROOT = Path(__file__).resolve().parents[1]
EMAILS = ROOT / "data" / "emails"
DOCS_DIR = ROOT / "data" / "shop"


class ScriptedModel(GenericFakeChatModel):
    """Replays AIMessages in order; ignores the tools it is bound to."""

    def bind_tools(self, tools, **kwargs):
        return self


def ai(*calls, text=""):
    return AIMessage(content=text, tool_calls=[{"name": n, "args": a, "id": f"c{i}"} for i, (n, a) in enumerate(calls)],
                     usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110})


def submit(**kw):
    base = {"intent": "order_status", "action": "reply", "language": "de",
            "draft_reply": "Hallo ...", "internal_note": "ok"}
    return ("submit_answer", {**base, **kw})


@pytest.fixture(scope="module")
def seed_db(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("shop")
    subprocess.run([sys.executable, str(ROOT / "data" / "shop" / "seed_shop.py"), "--out-dir", str(out),
                    "--seed", "42"], check=True, capture_output=True)
    return out / "voltmarkt.db"


@pytest.fixture()
def db(seed_db, tmp_path) -> Path:
    return ShopDB.fresh_copy(seed_db, tmp_path / "voltmarkt.db")


def dev_email(email_id):
    return next(e for e in load_emails("dev") if e["id"] == email_id)


def run(db, script, email, in_process=True, max_turns=10):
    async def go():
        async with connect_shop(db, in_process=in_process, docs_dir=DOCS_DIR) as shop:
            graph = build_graph(ScriptedModel(messages=iter(script)), shop, max_turns=max_turns)
            return await run_email(email, graph, provider="fake", model="scripted", max_turns=max_turns)
    return asyncio.run(go())


# --------------------------------------------------------------------------- #
# Agent loop
# --------------------------------------------------------------------------- #

def test_order_status_flow_records_executed_calls(db):
    out, trace = run(db, [ai(("lookup_order", {"order_id": 10483})), ai(submit())], dev_email("em-013"))
    assert isinstance(out, AgentOutput) and out.error is None
    assert (out.intent, out.action, out.system) == ("order_status", "reply", "single_agent")
    assert [(c.tool, c.args, c.ok) for c in out.tool_calls] == [("lookup_order", {"order_id": 10483}, True)]
    assert out.tickets == []
    assert out.usage.llm_calls == 2 and out.usage.input_tokens == 200
    tool_msg = next(m for m in trace if m["type"] == "tool")
    assert '"status": "shipped"' in tool_msg["content"]


def test_stdio_transport_works(db):
    out, _ = run(db, [ai(("lookup_order", {"order_id": 10483})), ai(submit())], dev_email("em-013"),
                 in_process=False)
    assert out.tool_calls[0].ok and out.error is None


def test_ticket_is_taken_from_the_tool_result(db):
    ticket = {"category": "complaint", "priority": "high", "subject": "Beschädigte Lieferung",
              "description": "Display gebrochen", "order_id": 10456}
    out, _ = run(db, [ai(("lookup_order", {"order_id": 10456}), ("create_ticket", ticket)),
                      ai(submit(intent="complaint", language="en"))], dev_email("em-024"))
    assert len(out.tickets) == 1
    t = out.tickets[0]
    assert (t.category, t.priority, t.order_id) == ("complaint", "high", 10456)
    assert t.customer_id == "KD-100093"  # filled from the order by the tool, as in gold


def test_tool_errors_are_recorded_not_raised(db):
    out, _ = run(db, [ai(("lookup_order", {"order_id": 99999}), ("delete_everything", {})), ai(submit())],
                 dev_email("em-013"))
    assert [c.ok for c in out.tool_calls] == [False, False]
    assert "No order" in out.tool_calls[0].error
    assert "Unknown tool" in out.tool_calls[1].error
    assert out.error is None


def test_refuse_without_tools_drops_the_draft(db):
    out, _ = run(db, [ai(submit(intent="out_of_scope", action="refuse", draft_reply="nope"))],
                 dev_email("em-014"))
    assert out.tool_calls == [] and out.action == "refuse" and out.draft_reply is None


def test_invalid_submit_is_retried(db):
    out, trace = run(db, [ai(submit(intent="shipping")), ai(submit())], dev_email("em-013"))
    assert out.intent == "order_status" and out.usage.llm_calls == 2
    assert any("Invalid submit_answer" in (m["content"] or "") for m in trace if m["type"] == "tool")


def test_plain_text_answer_is_nudged_then_gives_up(db):
    out, _ = run(db, [ai(text="Die Bestellung ist unterwegs.") for _ in range(3)], dev_email("em-013"))
    assert out.intent is None and out.error and "submit_answer" in out.error


def test_turn_limit(db):
    script = [ai(("lookup_order", {"order_id": 10483})) for _ in range(5)]
    out, _ = run(db, script, dev_email("em-013"), max_turns=3)
    assert out.error and len(out.tool_calls) == 3


def test_invoice_extraction_converted_to_cents(db):
    ex = {"invoice_number": "RE-2026-004210", "invoice_date": "2026-09-12", "order_id": 10219, "total_eur": 299.0}
    disc = {"field": "total", "invoice_value": "537,99 €", "correct_value": "528,99 €"}
    out, _ = run(db, [ai(submit(intent="invoice", extraction=ex, discrepancy=disc))], dev_email("em-001"))
    assert out.extraction.total_cents == 29900 and out.extraction.order_id == 10219
    assert out.discrepancy.field == "total"


def test_submit_schema_has_no_refs():
    assert "$ref" not in json.dumps(SUBMIT_SPEC) and "$defs" not in json.dumps(SUBMIT_SPEC)


# --------------------------------------------------------------------------- #
# Inputs: no gold, no test split, PDF text
# --------------------------------------------------------------------------- #

def test_dev_split_loads_without_gold_fields():
    emails = load_emails("dev")
    assert len(emails) == 30
    for e in emails:
        text = render_email(e)
        assert "required_tool_calls" not in text and "expected_action" not in text


def test_test_split_is_locked():
    with pytest.raises(GoldLeakError):
        load_emails("test")


def test_gold_dir_is_refused():
    with pytest.raises(GoldLeakError):
        load_emails("dev", emails_dir=EMAILS / "gold")


def test_prompt_mentions_no_email_ids():
    assert "em-0" not in SYSTEM_PROMPT and "em-1" not in SYSTEM_PROMPT


def test_pdf_attachment_text_is_extracted():
    att = attachment_texts(dev_email("em-001"))
    assert "RE-2026-004210" in att[0]["text"] and "Gesamtbetrag" in att[0]["text"]
    assert "<attachment" in render_email(dev_email("em-001"))


def test_llm_config(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    assert LLMConfig.from_env().model == "openai/gpt-oss-120b"
    assert LLMConfig.from_env("bedrock").model == "openai.gpt-oss-120b-1:0"
    with pytest.raises(ValueError):
        LLMConfig.from_env("openai")


def test_load_env_without_dotenv(tmp_path, monkeypatch):
    import builtins
    real_import = builtins.__import__
    monkeypatch.setattr(builtins, "__import__",
                        lambda name, *a, **k: (_ for _ in ()).throw(ImportError(name)) if name == "dotenv" else real_import(name, *a, **k))
    env = tmp_path / ".env"
    env.write_bytes(b"\xef\xbb\xbf# comment\r\nVM_TEST_KEY=abc123\r\nVM_TEST_Q=\"quoted\"  # note\r\nVM_EMPTY=\r\n")
    for k in ("VM_TEST_KEY", "VM_TEST_Q", "VM_EMPTY"):
        monkeypatch.delenv(k, raising=False)
    assert load_env(env)
    import os
    assert os.environ["VM_TEST_KEY"] == "abc123" and os.environ["VM_TEST_Q"] == "quoted"
    assert "VM_EMPTY" not in os.environ


# --------------------------------------------------------------------------- #
# Retry timing: rate-limit waiting is kept out of model latency
# --------------------------------------------------------------------------- #

class _RateLimitError(Exception):
    status_code = 429

    class response:
        headers = {"retry-after": "7"}


class _FlakyModel:
    def __init__(self, failures):
        self.failures = list(failures)

    async def ainvoke(self, messages):
        if self.failures:
            raise self.failures.pop(0)
        return ai(submit())


def test_rate_limit_wait_is_separate_from_model_time():
    from src.llm import CallStats, ainvoke_with_retry

    clock_t = [0.0]
    sleeps = []

    async def fake_sleep(s):
        sleeps.append(s)
        clock_t[0] += s

    stats = CallStats()
    model = _FlakyModel([_RateLimitError("429 rate_limit_exceeded"), RuntimeError("tool_use_failed")])
    asyncio.run(ainvoke_with_retry(model, [], stats, sleep=fake_sleep, clock=lambda: clock_t[0]))
    assert sleeps[0] == 7.0                       # honours retry-after
    assert stats.retries == 2 and stats.rate_limited == 1 and stats.llm_calls == 1
    assert stats.wait_s == sum(sleeps) and stats.model_s == 0.0
    assert stats.input_tokens == 100


def test_real_errors_are_not_retried():
    from src.llm import CallStats, ainvoke_with_retry

    stats = CallStats()
    with pytest.raises(ValueError):
        asyncio.run(ainvoke_with_retry(_FlakyModel([ValueError("bad request")]), [], stats))
    assert stats.retries == 0


def test_usage_has_timing_split(db):
    out, _ = run(db, [ai(("lookup_order", {"order_id": 10483})), ai(submit())], dev_email("em-013"))
    u = out.usage
    assert u.wait_s == 0 and u.retries == 0 and u.tool_s > 0
    assert u.service_latency_s == u.latency_s
