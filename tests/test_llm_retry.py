"""Retry loop: one printed line per retry, fail fast on daily quotas and very long waits."""

import asyncio

import pytest
from langchain_core.messages import AIMessage

from src.llm import CallStats, QuotaExhaustedError, ainvoke_with_retry, error_message, quota_error_in

TPD = ("Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-120b` in "
       "organization `org_01abc` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199500, "
       "Requested 7000. Please try again in 42m10.5s. Need more tokens? Upgrade to Dev Tier today at "
       "https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}")
TPM = ("Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-120b` in "
       "organization `org_01abc` service tier `on_demand` on tokens per minute (TPM): Limit 8000, Used 6000, "
       "Requested 4000. Please try again in 15.2s. Need more tokens?', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}")


class RateLimitError(Exception):
    status_code = 429

    class response:
        headers = {}


class Flaky:
    def __init__(self, failures):
        self.failures = list(failures)
        self.calls = 0

    async def ainvoke(self, messages):
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        return AIMessage("ok", usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2})


def go(model, **kw):
    lines, sleeps = [], []

    async def sleep(s):
        sleeps.append(s)

    stats = CallStats()
    result = asyncio.run(ainvoke_with_retry(model, [], stats, sleep=sleep, log=lines.append, **kw))
    return result, stats, lines, sleeps


def test_per_minute_limit_waits_and_prints_one_line():
    _, stats, lines, sleeps = go(Flaky([RateLimitError(TPM)]))
    assert sleeps == [pytest.approx(15.2)]
    assert len(lines) == 1 and "tokens per minute" in lines[0] and "waiting 15.2s" in lines[0]
    assert "org_01abc" not in lines[0] and "Upgrade" not in lines[0]
    assert stats.rate_limited == 1


def test_daily_limit_fails_fast():
    model = Flaky([RateLimitError(TPD)])
    with pytest.raises(QuotaExhaustedError) as exc:
        go(model)
    assert model.calls == 1
    assert "tokens per day" in str(exc.value) and "42 min" in str(exc.value)
    assert "org_01abc" not in str(exc.value)


def test_long_retry_after_fails_fast():
    e = RateLimitError("429 rate_limit_exceeded")
    e.response = type("R", (), {"headers": {"retry-after": "900"}})()
    with pytest.raises(QuotaExhaustedError):
        go(Flaky([e]), max_wait_s=300)


def test_transient_error_is_logged():
    _, stats, lines, _ = go(Flaky([RuntimeError("tool_use_failed: bad json")]))
    assert stats.retries == 1 and lines[0].startswith("    retry 1/7: transient")


def test_error_message_without_provider_text():
    assert error_message(ValueError("boom")) == "boom"


def test_run_stops_on_quota(tmp_path, monkeypatch):
    """The runner stops the whole run instead of writing 30 error rows."""
    import argparse
    import subprocess
    import sys
    from pathlib import Path

    import src.baseline.run as runmod
    root = Path(__file__).resolve().parents[1]
    out = tmp_path / "shop"
    subprocess.run([sys.executable, str(root / "data" / "shop" / "seed_shop.py"), "--out-dir", str(out),
                    "--seed", "42"], check=True, capture_output=True)

    class QuotaModel(Flaky):
        def bind_tools(self, tools, **kw):
            return self

    monkeypatch.setattr(runmod, "make_chat_model", lambda cfg: QuotaModel([RateLimitError(TPD)] * 5))
    monkeypatch.setattr(runmod, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(runmod, "SEED_DB", out / "voltmarkt.db")
    monkeypatch.setenv("GROQ_API_KEY", "unused")
    args = argparse.Namespace(provider="groq", model=None, temperature=None, split="dev", final=False,
                              ids="em-013,em-014", limit=None, repeat=1, run_name="q", max_turns=10,
                              in_process=True)
    with pytest.raises(BaseException) as exc:
        asyncio.run(runmod.run(args))
    assert quota_error_in(exc.value) is not None
    assert (tmp_path / "q" / "predictions.jsonl").read_text() == ""


def test_main_prints_stop_message(monkeypatch, capsys):
    import src.agents.run as runmod

    async def boom(args):
        raise BaseExceptionGroup("mcp", [QuotaExhaustedError("Provider quota reached (429: tokens per day)")])
    monkeypatch.setattr(runmod, "run", boom)
    with pytest.raises(SystemExit) as exc:
        runmod.main(["--ids", "em-013"])
    assert exc.value.code == 2
    assert "STOPPED" in capsys.readouterr().err


def test_verbose_prints_each_step(capsys, monkeypatch, tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    from src.baseline.agent import build_graph, run_email
    from src.emails import load_emails
    from src.llm import set_verbose
    from src.tools.client import connect_shop

    class Scripted(GenericFakeChatModel):
        def bind_tools(self, tools, **kw):
            return self

    def ai(name, args):
        return AIMessage("", tool_calls=[{"name": name, "args": args, "id": "c1"}],
                         usage_metadata={"input_tokens": 5, "output_tokens": 1, "total_tokens": 6})

    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, str(root / "data" / "shop" / "seed_shop.py"), "--out-dir", str(tmp_path),
                    "--seed", "42"], check=True, capture_output=True)
    email = next(e for e in load_emails("dev") if e["id"] == "em-013")
    script = [ai("lookup_order", {"order_id": 10483}),
              ai("submit_answer", {"intent": "order_status", "action": "reply", "language": "de",
                                   "draft_reply": "x", "internal_note": "y"})]

    async def go():
        async with connect_shop(tmp_path / "voltmarkt.db") as shop:   # stdio subprocess
            graph = build_graph(Scripted(messages=iter(script)), shop)
            return await run_email(email, graph, provider="fake", model="s")

    set_verbose(True)
    try:
        out, _ = asyncio.run(go())
    finally:
        set_verbose(False)
    err = capsys.readouterr().err
    assert out.error is None
    for needle in ("starting MCP shop server (subprocess", "MCP server ready", "model call 1 done",
                   "tool lookup_order", "lookup_order ok", "MCP server stopped"):
        assert needle in err, (needle, err)


def test_hanging_model_call_times_out_and_retries(monkeypatch):
    import src.llm as llm

    monkeypatch.setattr(llm, "REQUEST_TIMEOUT_S", -14.9)   # guard = 0.1 s

    class Hangs(Flaky):
        async def ainvoke(self, messages):
            self.calls += 1
            if self.calls == 1:
                await asyncio.sleep(10)
            return await super().ainvoke(messages)

    lines = []
    stats = CallStats()
    model = Hangs([])
    asyncio.run(ainvoke_with_retry(model, [], stats, log=lines.append))
    assert stats.retries == 1 and stats.llm_calls == 1 and "TimeoutError" in lines[0]
