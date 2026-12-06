"""Cerebras provider: built from shared config, OpenAI-compatible wire format, pacing, quota errors.
No network: an httpx mock transport plays the Cerebras API."""

import asyncio
import json

import httpx
import pytest

import src.llm as llm
from src.llm import CallStats, LLMConfig, QuotaExhaustedError, ainvoke_with_retry, make_chat_model


@pytest.fixture(autouse=True)
def _reset_pacing():
    yield
    llm.set_max_rpm(0)


def test_config_defaults(monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    assert LLMConfig.from_env("cerebras").model == "gpt-oss-120b"


def test_missing_key_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("CEREBRAS_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="CEREBRAS_API_KEY"):
        make_chat_model(LLMConfig.from_env("cerebras"))


def test_tool_call_round_trip(monkeypatch):
    """Request goes to api.cerebras.ai with the tools; the tool call in the answer is parsed."""
    monkeypatch.setenv("CEREBRAS_API_KEY", "test-key")
    monkeypatch.delenv("LLM_MAX_RPM", raising=False)
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "id": "c1", "object": "chat.completion", "created": 0, "model": "gpt-oss-120b",
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": "t1", "type": "function",
                                "function": {"name": "lookup_order", "arguments": "{\"order_id\": 10483}"}}]}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 15, "total_tokens": 135}})

    model = make_chat_model(LLMConfig.from_env("cerebras"))
    model.async_client = None  # rebuilt below with the mock transport
    from langchain_openai import ChatOpenAI
    model = ChatOpenAI(**{**model.model_dump(include={"model_name", "temperature", "max_tokens", "max_retries"}),
                          "base_url": llm.CEREBRAS_BASE_URL, "api_key": "test-key",
                          "http_async_client": httpx.AsyncClient(transport=httpx.MockTransport(handler))})
    tool = {"type": "function", "function": {"name": "lookup_order", "description": "x",
                                             "parameters": {"type": "object", "properties": {"order_id": {"type": "integer"}}}}}
    stats = CallStats()
    msg = asyncio.run(ainvoke_with_retry(model.bind_tools([tool]), [("user", "Wo ist 10483?")], stats))
    assert seen["url"] == "https://api.cerebras.ai/v1/chat/completions"
    assert seen["auth"] == "Bearer test-key" and seen["body"]["model"] == "gpt-oss-120b"
    assert seen["body"]["tools"][0]["function"]["name"] == "lookup_order"
    assert msg.tool_calls[0]["name"] == "lookup_order" and msg.tool_calls[0]["args"] == {"order_id": 10483}
    assert (stats.input_tokens, stats.output_tokens) == (120, 15)


def test_factory_settings(monkeypatch):
    monkeypatch.setenv("CEREBRAS_API_KEY", "test-key")
    monkeypatch.delenv("LLM_MAX_RPM", raising=False)
    m = make_chat_model(LLMConfig.from_env("cerebras", temperature=0))
    assert m.openai_api_base == "https://api.cerebras.ai/v1" and m.max_retries == 0
    assert m.request_timeout == llm.REQUEST_TIMEOUT_S
    assert llm._pace["interval"] == 12.0           # 5 requests per minute


class _Ok:
    async def ainvoke(self, messages):
        from langchain_core.messages import AIMessage
        return AIMessage("ok")


def test_pacing_waits_between_calls_and_counts_as_waiting():
    llm.set_max_rpm(5)
    t = [0.0]
    sleeps = []

    async def sleep(s):
        sleeps.append(s)
        t[0] += s

    stats = CallStats()

    async def go():
        for _ in range(3):
            await ainvoke_with_retry(_Ok(), [], stats, sleep=sleep, clock=lambda: t[0])
            t[0] += 2.0   # the agent does 2 s of other work between calls
    asyncio.run(go())
    assert sleeps == [pytest.approx(10.0), pytest.approx(10.0)]
    assert stats.wait_s == pytest.approx(20.0) and stats.model_s == 0


class _Raises:
    def __init__(self, exc):
        self.exc = exc

    async def ainvoke(self, messages):
        raise self.exc


class _HTTPError(Exception):
    def __init__(self, status, text):
        super().__init__(text)
        self.status_code = status


@pytest.mark.parametrize("status,text", [
    (429, "Error code: 429 - {'message': 'Tokens per day limit exceeded - too many tokens processed.', "
          "'type': 'too_many_tokens_error', 'param': 'quota', 'code': 'token_quota_exceeded'}"),
    (402, "Error code: 402 - {'message': 'Payment required', 'type': 'payment_required'}"),
])
def test_quota_errors_stop_at_once(status, text):
    with pytest.raises(QuotaExhaustedError) as exc:
        asyncio.run(ainvoke_with_retry(_Raises(_HTTPError(status, text)), [], CallStats(), log=lambda s: None))
    assert str(status) in str(exc.value)


def test_per_minute_limit_is_retried():
    calls = []

    class Once:
        async def ainvoke(self, messages):
            calls.append(1)
            if len(calls) == 1:
                raise _HTTPError(429, "Error code: 429 - {'message': 'Requests per minute limit exceeded - "
                                      "too many requests sent.', 'type': 'too_many_requests_error'}")
            from langchain_core.messages import AIMessage
            return AIMessage("ok")

    lines = []

    async def sleep(s):
        pass
    stats = CallStats()
    asyncio.run(ainvoke_with_retry(Once(), [], stats, sleep=sleep, log=lines.append))
    assert stats.rate_limited == 1 and "Requests per minute limit exceeded" in lines[0]
