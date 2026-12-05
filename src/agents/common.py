"""Pieces every agent of the multi-agent system shares.

* ``submit_spec``: a Pydantic model as a tool definition. Each agent ends by calling its own
  submit tool, the same structured-output-by-tool-call pattern as the baseline's
  ``submit_answer`` (works on Groq and Bedrock).
* ``ToolRunner``: executes shop tools over MCP for one agent, only the tools that agent is
  allowed to use, and records every attempted call as a ``ToolCallRecord`` with ``agent`` set.
  ``create_ticket`` is not executed here: it is validated and kept as a proposal, and the
  graph creates the ticket only after the human approved (see ``src/graph.py``).
* ``agent_loop``: the model / tools / submit loop of one agent, with the baseline's retry,
  nudge and turn-limit behaviour, and per-agent token accounting.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Type

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, ValidationError

from src.baseline.agent import _inline_refs
from src.llm import CallStats, ainvoke_with_retry
from src.schemas import CreateTicketInput, ToolCallRecord
from src.tools.client import ShopTools

WRITE_TOOLS = frozenset({"create_ticket"})
MAX_NUDGES = 2
MAX_TOOL_TEXT = 6000  # characters of a tool result shown to later agents (reviewer, action)


def submit_spec(name: str, model: Type[BaseModel]) -> dict[str, Any]:
    return {"type": "function",
            "function": {"name": name, "description": (model.__doc__ or "").strip(),
                         "parameters": _inline_refs(model.model_json_schema())}}


def stats_of(config) -> CallStats:
    return config["configurable"]["stats"]


# --------------------------------------------------------------------------- #
# Tool execution
# --------------------------------------------------------------------------- #

@dataclass
class ToolRunner:
    """Runs the shop tools one agent may use. Shared across agents of one email."""
    shop: ShopTools
    records: list[dict] = field(default_factory=list)          # every attempted call
    results: list[dict] = field(default_factory=list)          # successful read results, for later agents
    ticket_proposal: Optional[dict] = None                      # validated create_ticket args

    async def run(self, agent: str, allowed: frozenset[str], name: str, args: dict, stats: CallStats) -> tuple[bool, str]:
        if name not in allowed:
            msg = (f"Tool {name!r} is not available to the {agent} agent. "
                   f"Available: {sorted(allowed) or 'none'}.")
            self._record(agent, name, args, False, msg)
            return False, msg
        if name in WRITE_TOOLS:
            return self._propose_ticket(agent, args)
        t0 = time.perf_counter()
        res = await self.shop.call(name, args)
        stats.tool_s += time.perf_counter() - t0
        self._record(agent, name, args, res.ok, None if res.ok else res.text)
        if res.ok:
            self.results.append({"agent": agent, "tool": name, "args": args,
                                 "text": res.text[:MAX_TOOL_TEXT]})
        return res.ok, res.text

    def _propose_ticket(self, agent: str, args: dict) -> tuple[bool, str]:
        try:
            CreateTicketInput.model_validate(args)
        except ValidationError as e:
            msg = f"Invalid create_ticket arguments, fix and call again:\n{e}"
            self._record(agent, "create_ticket", args, False, msg)
            return False, msg
        replaced = self.ticket_proposal is not None
        self.ticket_proposal = {"agent": agent, "args": dict(args)}
        return True, ("Ticket proposal recorded" + (" (replaces the earlier proposal)" if replaced else "")
                      + ". It is created after a human approves the reply; do not mention a ticket "
                        "number in the reply. Only one ticket per email.")

    def _record(self, agent: str, name: str, args: dict, ok: bool, error: Optional[str]) -> None:
        self.records.append(ToolCallRecord(tool=name, args=args, ok=ok, error=error,
                                           agent=agent).model_dump())


# --------------------------------------------------------------------------- #
# One agent: model -> tools -> model ... -> submit
# --------------------------------------------------------------------------- #

@dataclass
class LoopResult:
    final: Optional[dict]
    messages: list[AnyMessage]
    turns: int
    usage: dict[str, Any]


def _trace(messages: list[AnyMessage]) -> list[dict]:
    return [m.model_dump(mode="json", include={"type", "content", "tool_calls", "name", "status"})
            for m in messages]


async def agent_loop(*, agent: str, llm, system: str, user: str, submit_name: str,
                     submit_model: Type[BaseModel], stats: CallStats,
                     runner: Optional[ToolRunner] = None, allowed: frozenset[str] = frozenset(),
                     max_turns: int = 6, history: Optional[list[AnyMessage]] = None) -> LoopResult:
    """Run one agent until its submit tool validates, or ``max_turns`` model calls.

    ``history`` continues an earlier conversation of the same agent (used for a revision).
    """
    specs = [s for s in (runner.shop.tool_specs if runner else []) if s["function"]["name"] in allowed]
    model = llm.bind_tools(specs + [submit_spec(submit_name, submit_model)])
    messages: list[AnyMessage] = list(history or []) + [HumanMessage(user)]
    before = (stats.llm_calls, stats.input_tokens, stats.output_tokens, stats.model_s)
    final, turns, nudges = None, 0, 0
    while final is None and turns < max_turns:
        response = await ainvoke_with_retry(model, [SystemMessage(system), *messages], stats)
        turns += 1
        messages.append(response)
        if not (isinstance(response, AIMessage) and response.tool_calls):
            if nudges >= MAX_NUDGES:
                break
            nudges += 1
            messages.append(HumanMessage(f"Finish by calling {submit_name} with your result."))
            continue
        for call in response.tool_calls:
            name, args = call["name"], call.get("args") or {}
            if name == submit_name:
                if final is not None:
                    content = "Already submitted."
                else:
                    try:
                        final = submit_model.model_validate(args).model_dump()
                        content = "Submitted."
                    except ValidationError as e:
                        content = f"Invalid {submit_name} arguments, fix and call again:\n{e}"
                messages.append(ToolMessage(content, tool_call_id=call["id"], name=name))
            elif final is not None:
                messages.append(ToolMessage("Ignored: already submitted.", tool_call_id=call["id"], name=name))
            elif runner is None:
                messages.append(ToolMessage(f"No tools available; call {submit_name}.",
                                            tool_call_id=call["id"], name=name, status="error"))
            else:
                ok, text = await runner.run(agent, allowed, name, args, stats)
                messages.append(ToolMessage(text, tool_call_id=call["id"], name=name,
                                            status="success" if ok else "error"))
    usage = {"llm_calls": stats.llm_calls - before[0], "input_tokens": stats.input_tokens - before[1],
             "output_tokens": stats.output_tokens - before[2], "model_s": round(stats.model_s - before[3], 3)}
    return LoopResult(final, messages, turns, usage)


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=1)


def trace_entry(agent: str, res: LoopResult, start: int = 0) -> dict:
    return {"agent": agent, "turns": res.turns, "usage": res.usage, "final": res.final,
            "messages": _trace(res.messages[start:])}
