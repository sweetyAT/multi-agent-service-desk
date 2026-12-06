"""Chat model factory shared by the baseline and the multi-agent system.

Pick the provider with ``LLM_PROVIDER`` (or ``--provider``) and the model with
``LLM_MODEL`` (or ``--model``). Both systems must be compared with the same model.

| Provider | Default model | Credentials |
|---|---|---|
| ``groq`` (cheap dev runs) | ``openai/gpt-oss-120b`` | ``GROQ_API_KEY`` |
| ``bedrock`` (main) | ``openai.gpt-oss-120b-1:0`` | AWS credentials + ``AWS_REGION`` |
| ``cerebras`` (free trial) | ``gpt-oss-120b`` | ``CEREBRAS_API_KEY`` |

Cerebras is called through its OpenAI-compatible API (``langchain-openai``). Its free trial
allows 5 requests per minute, so calls are spaced automatically (``LLM_MAX_RPM``).

Keys live in ``.env`` (git-ignored); see ``.env.example``.
"""

from __future__ import annotations

import asyncio
import os
import random
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from langchain_core.language_models.chat_models import BaseChatModel

ROOT = Path(__file__).resolve().parents[1]
# Seconds one model request may take before it is cancelled and retried (env LLM_TIMEOUT_S).
REQUEST_TIMEOUT_S = float(os.environ.get("LLM_TIMEOUT_S", "120"))
_VERBOSE = False
_T0 = time.perf_counter()


def set_verbose(on: bool = True) -> None:
    """--verbose: print each step (MCP start, model calls, tool calls) with a timestamp."""
    global _VERBOSE
    _VERBOSE = on
    os.environ["VM_VERBOSE"] = "1" if on else ""


def is_verbose() -> bool:
    return _VERBOSE or os.environ.get("VM_VERBOSE") == "1"


def vlog(msg: str) -> None:
    if is_verbose():
        print(f"    [{time.perf_counter() - _T0:7.1f}s] {msg}", file=sys.stderr, flush=True)


INSTALL_HINT = 'Install the dependencies first: pip install -e ".[dev]"'


def load_env(path: Path | str = ROOT / ".env") -> bool:
    """Load KEY=VALUE lines from the repo's .env into os.environ (real env vars win).

    Uses python-dotenv when installed, otherwise a small built-in parser, so a missing
    package can never silently hide the API key.
    """
    path = Path(path)
    if not path.is_file():
        return False
    try:
        from dotenv import load_dotenv
    except ImportError:
        for raw in path.read_text(encoding="utf-8-sig").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.removeprefix("export ").split("=", 1)
            key, value = key.strip(), value.split(" #")[0].strip().strip("'\"")
            if key and value and key not in os.environ:
                os.environ[key] = value
        return True
    return load_dotenv(path, override=False)


DEFAULT_MODELS = {
    "groq": "openai/gpt-oss-120b",
    "bedrock": "openai.gpt-oss-120b-1:0",
    "cerebras": "gpt-oss-120b",
}
# Smaller model with its own daily quota on Groq: for prompt and code iteration only,
# never for the reported comparison (``--small`` in the runners).
SMALL_MODELS = {"groq": "openai/gpt-oss-20b", "bedrock": "openai.gpt-oss-20b-1:0"}
CEREBRAS_BASE_URL = "https://api.cerebras.ai/v1"
# Requests per minute the client keeps to by itself (0 = no limit). Override with LLM_MAX_RPM.
DEFAULT_RPM = {"cerebras": 5}


@dataclass(frozen=True)
class LLMConfig:
    provider: str
    model: str
    temperature: float = 0.0
    max_tokens: int = 4096
    reasoning_effort: Optional[str] = None  # gpt-oss on Groq: low / medium / high

    @classmethod
    def from_env(cls, provider: Optional[str] = None, model: Optional[str] = None,
                 temperature: Optional[float] = None) -> "LLMConfig":
        provider = (provider or os.environ.get("LLM_PROVIDER") or "groq").lower()
        if provider not in DEFAULT_MODELS:
            raise ValueError(f"Unknown LLM provider {provider!r}; use one of {sorted(DEFAULT_MODELS)}")
        model = model or os.environ.get("LLM_MODEL") or DEFAULT_MODELS[provider]
        if temperature is None:
            temperature = float(os.environ.get("LLM_TEMPERATURE", "0"))
        return cls(provider=provider, model=model, temperature=temperature,
                   reasoning_effort=os.environ.get("LLM_REASONING_EFFORT") or None)


def make_chat_model(cfg: LLMConfig) -> BaseChatModel:
    """Build the LangChain chat model. Provider packages are imported lazily.
    Also sets the client-side request pacing for the provider (``LLM_MAX_RPM``)."""
    rpm = os.environ.get("LLM_MAX_RPM")
    set_max_rpm(float(rpm) if rpm else DEFAULT_RPM.get(cfg.provider, 0))
    if cfg.provider == "groq":
        if not os.environ.get("GROQ_API_KEY"):
            raise RuntimeError(f"GROQ_API_KEY is not set. Put it in {ROOT / '.env'} (see .env.example).")
        try:
            from langchain_groq import ChatGroq
        except ImportError as e:
            raise RuntimeError(f"{e}. {INSTALL_HINT}") from None

        kwargs = {}
        if cfg.reasoning_effort:
            kwargs["reasoning_effort"] = cfg.reasoning_effort
        # max_retries=0: retries happen in ainvoke_with_retry, which times the waiting.
        # request_timeout: without it the Groq client can wait forever on a stalled connection.
        return ChatGroq(model=cfg.model, temperature=cfg.temperature, max_tokens=cfg.max_tokens,
                        max_retries=0, request_timeout=REQUEST_TIMEOUT_S, **kwargs)
    if cfg.provider == "bedrock":
        try:
            from langchain_aws import ChatBedrockConverse
        except ImportError as e:
            raise RuntimeError(f"{e}. {INSTALL_HINT}") from None

        from botocore.config import Config

        return ChatBedrockConverse(model=cfg.model, temperature=cfg.temperature,
                                   max_tokens=cfg.max_tokens,
                                   region_name=os.environ.get("AWS_REGION") or None,
                                   config=Config(retries={"max_attempts": 1, "mode": "standard"},
                                                 connect_timeout=10, read_timeout=REQUEST_TIMEOUT_S))
    if cfg.provider == "cerebras":
        key = os.environ.get("CEREBRAS_API_KEY")
        if not key:
            raise RuntimeError(f"CEREBRAS_API_KEY is not set. Put it in {ROOT / '.env'} (see .env.example).")
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as e:
            raise RuntimeError(f"{e}. {INSTALL_HINT}") from None

        kwargs = {}
        if cfg.reasoning_effort:
            kwargs["reasoning_effort"] = cfg.reasoning_effort
        return ChatOpenAI(model=cfg.model, base_url=CEREBRAS_BASE_URL, api_key=key,
                          temperature=cfg.temperature, max_tokens=cfg.max_tokens, max_retries=0,
                          timeout=REQUEST_TIMEOUT_S, **kwargs)
    raise ValueError(f"Unknown LLM provider {cfg.provider!r}")


# --------------------------------------------------------------------------- #
# Retries with honest timing
# --------------------------------------------------------------------------- #
# Provider clients retry silently, so a rate-limited call looks like a slow model.
# Here the clients don't retry; this loop does, and it splits the wall-clock time into
# model time (the successful calls) and wait time (failed attempts + backoff sleeps).

MAX_ATTEMPTS = 8
MAX_BACKOFF_S = 60.0
# A wait longer than this (from retry-after or the error text) is not worth sitting through:
# fail fast instead. Override with LLM_MAX_RETRY_WAIT_S.
MAX_RETRY_WAIT_S = float(os.environ.get("LLM_MAX_RETRY_WAIT_S", "300"))
_DAILY_LIMIT = re.compile(r"per day|\bTPD\b|\bRPD\b|daily|insufficient_quota|credits? (?:exhausted|depleted)"
                          r"|out of credits|payment required", re.I)


_pace = {"interval": 0.0, "last": None}


def set_max_rpm(rpm: float) -> None:
    """Space model calls so at most ``rpm`` start per minute (0 = no pacing)."""
    _pace["interval"] = 60.0 / rpm if rpm and rpm > 0 else 0.0
    _pace["last"] = None


async def _wait_for_slot(stats: "CallStats", sleep, clock) -> None:
    """Pacing sleeps count as waiting (``wait_s``), like rate-limit backoff, not as model time."""
    if _pace["interval"] and _pace["last"] is not None:
        delay = _pace["last"] + _pace["interval"] - clock()
        if delay > 0:
            vlog(f"pacing: waiting {delay:.1f}s (max {60 / _pace['interval']:.0f} requests/min)")
            t0 = clock()
            await sleep(delay)
            stats.wait_s += clock() - t0
    _pace["last"] = clock()


class QuotaExhaustedError(RuntimeError):
    """The provider's quota is used up (e.g. Groq tokens per day). Retrying soon is pointless,
    so the whole run stops; predictions written so far are kept (score them with --partial)."""


def quota_error_in(exc: BaseException) -> Optional[QuotaExhaustedError]:
    """Find a QuotaExhaustedError, also inside the exception groups the MCP client raises."""
    if isinstance(exc, QuotaExhaustedError):
        return exc
    for inner in getattr(exc, "exceptions", None) or ():
        found = quota_error_in(inner)
        if found is not None:
            return found
    return None


@dataclass
class CallStats:
    llm_calls: int = 0          # successful model calls
    input_tokens: int = 0
    output_tokens: int = 0
    model_s: float = 0.0        # time inside successful model calls
    tool_s: float = 0.0         # time inside tool calls (filled by the agent)
    wait_s: float = 0.0         # failed attempts + sleeping before retries
    retries: int = 0
    rate_limited: int = 0       # retries caused by 429 / throttling
    errors: list[str] = field(default_factory=list)


def classify_error(e: Exception) -> Optional[str]:
    """'rate_limit', 'transient' (retry), or None (a real error: raise)."""
    name = type(e).__name__
    status = _status(e)
    code = ""
    resp = getattr(e, "response", None)
    if isinstance(resp, dict):  # botocore ClientError
        code = resp.get("Error", {}).get("Code", "")
    text = str(e)
    if status == 429 or "RateLimit" in name or code in ("ThrottlingException", "TooManyRequestsException") \
            or "rate_limit" in text.lower():
        return "rate_limit"
    if "tool_use_failed" in text:  # Groq: the model garbled a tool call; sampling again fixes it
        return "transient"
    if name in ("APIConnectionError", "APITimeoutError", "TimeoutError", "ConnectTimeout", "ReadTimeout", "InternalServerError", "ReadTimeoutError",
                "EndpointConnectionError") or (isinstance(status, int) and status >= 500) \
            or code in ("ServiceUnavailableException", "InternalServerException", "ModelNotReadyException"):
        return "transient"
    return None


def _status(e: Exception):
    status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
    resp = getattr(e, "response", None)
    if isinstance(resp, dict):
        status = status or resp.get("ResponseMetadata", {}).get("HTTPStatusCode")
    return status


def _retry_after(e: Exception) -> Optional[float]:
    headers = getattr(getattr(e, "response", None), "headers", None)
    try:
        value = headers.get("retry-after") if headers is not None else None
        if value is not None:
            return float(value)
    except (TypeError, ValueError, AttributeError):
        pass
    # Groq puts it in the text too: "Please try again in 7m12.5s" / "in 1h2m3s" / "in 850ms"
    m = re.search(r"try again in ((?:\d+(?:\.\d+)?(?:h|ms|m|s))+)", str(e))
    if not m:
        return None
    total = 0.0
    for num, unit in re.findall(r"(\d+(?:\.\d+)?)(h|ms|m|s)", m.group(1)):
        total += float(num) * {"h": 3600, "m": 60, "s": 1, "ms": 0.001}[unit]
    return total


def error_message(e: Exception, limit: int = 220) -> str:
    """The provider's own message, short and without account ids."""
    text = str(e)
    m = re.search(r"['\"]message['\"]:\s*['\"](.+?)['\"],\s*['\"](?:type|code)['\"]", text)
    msg = m.group(1) if m else text
    msg = re.sub(r"\s+in organization `?[\w-]+`?", "", msg)
    msg = re.sub(r"\s*(Need more tokens\?|Upgrade to).*$", "", msg)
    msg = " ".join(msg.split())
    return msg if len(msg) <= limit else msg[: limit - 3] + "..."


def _log(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


async def ainvoke_with_retry(model, messages, stats: CallStats, *, sleep=asyncio.sleep,
                             clock=time.perf_counter, max_attempts: int = MAX_ATTEMPTS,
                             max_wait_s: Optional[float] = None, log=_log):
    """Call the model; retry rate limits and transient errors with one printed line each.

    Raises ``QuotaExhaustedError`` at once if the provider says a daily limit is reached or
    asks to wait longer than ``max_wait_s`` (default ``MAX_RETRY_WAIT_S``)."""
    max_wait_s = MAX_RETRY_WAIT_S if max_wait_s is None else max_wait_s
    for attempt in range(1, max_attempts + 1):
        await _wait_for_slot(stats, sleep, clock)
        start = clock()
        vlog(f"model call {stats.llm_calls + 1} (attempt {attempt}) ...")
        try:
            # Second guard on top of the client's own timeout, so a call can never hang the run.
            response = await asyncio.wait_for(model.ainvoke(messages), REQUEST_TIMEOUT_S + 15)
        except asyncio.TimeoutError as e:
            raise_or_retry = TimeoutError(f"no answer from the model within {REQUEST_TIMEOUT_S + 15:.0f}s")
            raise_or_retry.__cause__ = e
            e = raise_or_retry
            stats.wait_s += clock() - start
            if attempt == max_attempts:
                log(f"    ! transient TimeoutError: {e} -- giving up after {attempt} attempts")
                raise e
            stats.retries += 1
            stats.errors.append("transient: TimeoutError")
            log(f"    retry {attempt}/{max_attempts - 1}: transient TimeoutError: {e} -- retrying now")
            continue
        except Exception as e:
            stats.wait_s += clock() - start
            vlog(f"model call failed after {clock() - start:.1f}s: {type(e).__name__}")
            kind = classify_error(e)
            status = _status(e) or type(e).__name__
            if status == 402 or (kind is None and _DAILY_LIMIT.search(str(e))):
                raise QuotaExhaustedError(f"Provider quota or credits used up ({status}: {error_message(e)}). "
                                          f"Stopping.") from e
            if kind is None:
                raise
            msg = error_message(e)
            delay = _retry_after(e)
            if kind == "rate_limit" and (_DAILY_LIMIT.search(str(e)) or (delay or 0) > max_wait_s):
                wait = f"; provider asks to wait {delay / 60:.0f} min" if delay else ""
                raise QuotaExhaustedError(
                    f"Provider quota reached ({status}: {msg}){wait}. Stopping instead of waiting. "
                    f"Try again later, or switch with --provider / --model (both systems must use the "
                    f"same model).") from e
            if attempt == max_attempts:
                log(f"    ! {kind} {status}: {msg} -- giving up after {attempt} attempts")
                raise
            stats.retries += 1
            stats.rate_limited += kind == "rate_limit"
            stats.errors.append(f"{kind}: {type(e).__name__}")
            if delay is None:
                delay = min(MAX_BACKOFF_S, 2 ** attempt) * (0.5 + random.random() / 2)
            delay = min(delay, max(MAX_BACKOFF_S, max_wait_s))
            log(f"    retry {attempt}/{max_attempts - 1}: {kind} {status}: {msg} -- waiting {delay:.1f}s")
            pause_start = clock()
            await sleep(delay)
            stats.wait_s += clock() - pause_start
            continue
        stats.model_s += clock() - start
        stats.llm_calls += 1
        meta = getattr(response, "usage_metadata", None) or {}
        stats.input_tokens += int(meta.get("input_tokens", 0) or 0)
        stats.output_tokens += int(meta.get("output_tokens", 0) or 0)
        calls = [c.get("name") for c in (getattr(response, "tool_calls", None) or [])]
        vlog(f"model call {stats.llm_calls} done in {clock() - start:.1f}s, "
             f"{meta.get('input_tokens', 0)}+{meta.get('output_tokens', 0)} tokens, "
             f"tool calls: {', '.join(calls) or 'none'}")
        return response
    raise RuntimeError("unreachable")
