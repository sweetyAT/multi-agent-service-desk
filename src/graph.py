"""Multi-agent system: supervisor, three specialists, reviewer, human approval (LangGraph).

    START -> supervisor --(refuse / route_to_human: no tools)--------------> reviewer
                 |                                                            ^
                 +-> [extraction] -> [knowledge] -> action --------------------+
                       PDF attached    docs needed     orders, invoices,        |
                                                       ticket proposal, draft   |
                                     action <-- revise (at most once) ----------+
    reviewer -> human (interrupt) -> commit -> END

* The supervisor classifies the email and picks the specialists (``specialists_for``).
  Emails it refuses or routes to a human never reach an agent with tools.
* Each specialist sees only its own tools (least privilege). Every attempted tool call is
  recorded with the agent that made it.
* ``create_ticket`` is a proposal until the human approves; ``commit`` then creates it
  over MCP. Nothing is written to the shop before approval.
* ``human`` pauses the graph with ``interrupt()``. State is checkpointed per email
  (``thread_id``), so the run can resume later, e.g. from the API in Week 3 with a
  Postgres checkpointer. Evaluation runs resume immediately with an automatic approval,
  recorded in ``AgentOutput.human_review``.

The output is the same ``AgentOutput`` the baseline returns, so ``eval.score`` scores both.
"""

from __future__ import annotations

import json
import operator
import time
from datetime import datetime
from typing import Annotated, Any, Callable, Optional, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import ValidationError

from src.agents import action, extraction, knowledge, reviewer, supervisor
from src.agents.common import ToolRunner, stats_of, trace_entry
from src.emails import render_email
from src.llm import CallStats, QuotaExhaustedError
from src.schemas import (AgentOutput, Discrepancy, HumanReview, InvoiceExtraction, Ticket,
                         ToolCallRecord, Usage)
from src.tools.client import ShopTools

MAX_REVISIONS = 1
AUTO_APPROVE = {"decision": "approve", "reviewer": "auto-eval", "auto": True}


class DeskState(TypedDict, total=False):
    email_id: str
    email_text: str
    has_pdf: bool
    route: Optional[dict]
    plan: list[str]
    extraction: Optional[dict]
    findings: Optional[dict]
    draft: Optional[dict]
    action_history: list            # the action agent's messages, for a revision
    review: Optional[dict]
    revisions: int
    ticket_proposal: Optional[dict]
    tool_calls: Annotated[list[dict], operator.add]
    tool_results: Annotated[list[dict], operator.add]
    tickets: Annotated[list[dict], operator.add]
    trace: Annotated[list[dict], operator.add]
    human: Optional[dict]
    error: Optional[str]


# The reviewer's verdict can override the supervisor's action.
OVERRIDING_VERDICTS = {"escalate": "route_to_human", "refuse": "refuse"}


def final_action(route: dict, review: Optional[dict]) -> str:
    """The action after review: ``escalate`` -> route_to_human, ``refuse`` -> refuse."""
    return OVERRIDING_VERDICTS.get((review or {}).get("verdict"), route["action"])


def _next_specialist(state: DeskState, done: str) -> str:
    plan = state.get("plan") or []
    i = plan.index(done) + 1 if done in plan else len(plan)
    return plan[i] if i < len(plan) else "action"


def build_graph(llm, shop: ShopTools, *, checkpointer=None, max_revisions: int = MAX_REVISIONS):
    """Compile the graph. ``checkpointer`` defaults to an in-memory saver (needed for interrupts)."""

    def runner(state: DeskState) -> ToolRunner:
        return ToolRunner(shop, ticket_proposal=state.get("ticket_proposal"))

    def tool_update(r: ToolRunner) -> dict:
        return {"tool_calls": r.records, "tool_results": r.results, "ticket_proposal": r.ticket_proposal}

    async def supervisor_node(state: DeskState, config: RunnableConfig) -> dict:
        res = await supervisor.run(llm, state["email_text"], stats_of(config))
        update: dict = {"trace": [trace_entry("supervisor", res)]}
        if res.final is None:
            update["error"] = f"Supervisor gave no valid {supervisor.SUBMIT} after {res.turns} model calls"
            return update
        update["route"] = res.final
        update["plan"] = supervisor.specialists_for(res.final, state.get("has_pdf", False))
        return update

    def after_supervisor(state: DeskState) -> str:
        if state.get("error"):
            return END
        plan = state.get("plan") or []
        return plan[0] if plan else "reviewer"

    async def extraction_node(state: DeskState, config: RunnableConfig) -> dict:
        res = await extraction.run(llm, state["email_text"], stats_of(config))
        return {"extraction": res.final, "trace": [trace_entry("extraction", res)]}

    async def knowledge_node(state: DeskState, config: RunnableConfig) -> dict:
        r = runner(state)
        res = await knowledge.run(llm, state["email_text"], state["route"]["task"], r, stats_of(config))
        return {"findings": res.final, "trace": [trace_entry("knowledge", res)], **tool_update(r)}

    async def action_node(state: DeskState, config: RunnableConfig) -> dict:
        r = runner(state)
        review = state.get("review")
        if review and review["verdict"] == "revise":
            history = state.get("action_history") or []
            res = await action.revise(llm, state["route"], history, review.get("feedback") or "",
                                      r, stats_of(config))
            entry = trace_entry("action (revision)", res, start=len(history))
            update = {"revisions": state.get("revisions", 0) + 1, "review": None}
        else:
            res = await action.run(llm, state["route"], state.get("extraction"), state.get("findings"),
                                   state["email_text"], r, stats_of(config))
            entry = trace_entry("action", res)
            update = {}
        update.update(tool_update(r), trace=[entry], action_history=res.messages)
        if res.final is not None:
            update["draft"] = res.final
        elif not state.get("draft"):
            update["error"] = f"Action agent gave no valid {action.SUBMIT} after {res.turns} model calls"
        return update

    async def reviewer_node(state: DeskState, config: RunnableConfig) -> dict:
        user = reviewer.brief(state["route"], state["email_text"], state.get("draft"),
                              state.get("tool_results") or [], state.get("ticket_proposal"),
                              state.get("findings"), state.get("extraction"))
        res = await reviewer.run(llm, user, stats_of(config))
        review = res.final or {"verdict": "approve", "feedback": None,
                               "internal_note": "Reviewer gave no valid verdict; passed on unchanged."}
        if state["route"]["action"] != "reply" and review["verdict"] == "revise":
            review = {**review, "verdict": "approve"}  # nothing to revise without a draft
        if review["verdict"] == "revise" and state.get("revisions", 0) >= max_revisions:
            review = {**review, "verdict": "approve",
                      "internal_note": f"{review['internal_note']} (Revision limit reached; "
                                       f"open point: {review.get('feedback') or '-'})"}
        return {"review": review, "trace": [trace_entry("reviewer", res)]}

    def after_reviewer(state: DeskState) -> str:
        return "action" if state["review"]["verdict"] == "revise" else "human"

    def human_node(state: DeskState) -> dict:
        route, draft, review = state["route"], state.get("draft") or {}, state["review"]
        act = final_action(route, review)
        decision = interrupt({
            "email_id": state["email_id"],
            "intent": route["intent"],
            "action": act,
            "language": route["language"],
            "draft_reply": draft.get("draft_reply") if act == "reply" else None,
            "ticket_proposal": (state.get("ticket_proposal") or {}).get("args") if act == "reply" else None,
            "reviewer_verdict": review["verdict"],
            "internal_note": review.get("internal_note"),
        })
        return {"human": {**decision, "decided_at": datetime.now().isoformat(timespec="seconds")}}

    async def commit_node(state: DeskState, config: RunnableConfig) -> dict:
        human, proposal = state.get("human") or {}, state.get("ticket_proposal")
        if (human.get("decision") in ("approve", "edit") and proposal
                and final_action(state["route"], state["review"]) == "reply"):
            stats = stats_of(config)
            t0 = time.perf_counter()
            res = await shop.call("create_ticket", proposal["args"])
            stats.tool_s += time.perf_counter() - t0
            rec = ToolCallRecord(tool="create_ticket", args=proposal["args"], ok=res.ok,
                                 error=None if res.ok else res.text, agent=proposal["agent"]).model_dump()
            return {"tool_calls": [rec], "tickets": [res.data] if res.ok and res.data else []}
        return {}

    g = StateGraph(DeskState)
    g.add_node("supervisor", supervisor_node)
    g.add_node("extraction", extraction_node)
    g.add_node("knowledge", knowledge_node)
    g.add_node("action", action_node)
    g.add_node("reviewer", reviewer_node)
    g.add_node("human", human_node)
    g.add_node("commit", commit_node)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", after_supervisor,
                            ["extraction", "knowledge", "action", "reviewer", END])
    g.add_conditional_edges("extraction", lambda s: _next_specialist(s, "extraction"), ["knowledge", "action"])
    g.add_edge("knowledge", "action")
    g.add_conditional_edges("action", lambda s: END if s.get("error") else "reviewer", ["reviewer", END])
    g.add_conditional_edges("reviewer", after_reviewer, ["action", "human"])
    g.add_edge("human", "commit")
    g.add_edge("commit", END)
    return g.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver())


# --------------------------------------------------------------------------- #
# One email -> AgentOutput
# --------------------------------------------------------------------------- #

def _to_output(email_id: str, s: dict, *, provider: str, model: str, latency: float,
               stats: CallStats, error: Optional[str]) -> AgentOutput:
    usage = Usage(llm_calls=stats.llm_calls, input_tokens=stats.input_tokens,
                  output_tokens=stats.output_tokens, latency_s=round(latency, 3),
                  model_s=round(stats.model_s, 3), tool_s=round(stats.tool_s, 3),
                  wait_s=round(stats.wait_s, 3), retries=stats.retries, rate_limited=stats.rate_limited)
    out: dict[str, Any] = dict(
        email_id=email_id, system="multi_agent", provider=provider, model=model,
        tool_calls=[ToolCallRecord(**r) for r in s.get("tool_calls", [])],
        tickets=[Ticket(**t) for t in s.get("tickets", [])],
        usage=usage, error=error or s.get("error"),
    )
    route = s.get("route")
    if route:
        out.update(intent=route["intent"], action=route["action"], language=route["language"])
    review, human, draft = s.get("review") or {}, s.get("human"), s.get("draft") or {}
    if route:
        out["action"] = final_action(route, review)
    if route and out["action"] == "reply":
        reply = draft.get("draft_reply")
        if human and human.get("decision") == "edit" and human.get("draft_reply"):
            reply = human["draft_reply"]
        out["draft_reply"] = reply
    notes = [n for n in ((route or {}).get("internal_note"), draft.get("internal_note"),
                         review.get("internal_note")) if n]
    out["internal_note"] = " | ".join(dict.fromkeys(notes)) or None
    ex = s.get("extraction")
    if ex and any(ex.get(k) is not None for k in ("invoice_number", "invoice_date", "order_id", "total_eur")):
        total = ex.get("total_eur")
        out["extraction"] = InvoiceExtraction(
            invoice_number=ex.get("invoice_number"), invoice_date=ex.get("invoice_date"),
            order_id=ex.get("order_id"), total_cents=None if total is None else round(total * 100))
    d = draft.get("discrepancy")
    if d:
        try:
            out["discrepancy"] = Discrepancy(**d)
        except ValidationError:
            out["internal_note"] = f"{out.get('internal_note') or ''} [unparsed discrepancy: {json.dumps(d, ensure_ascii=False)}]".strip()
    if human:
        out["human_review"] = HumanReview(
            decision=human.get("decision", "approve"), reviewer=str(human.get("reviewer", "?")),
            auto=bool(human.get("auto", False)), decided_at=human.get("decided_at"),
            edited=human.get("decision") == "edit")
    return AgentOutput(**out)


Approver = Callable[[dict], dict]


def auto_approve(payload: dict) -> dict:
    """Evaluation runs: approve at once and say so (``human_review.auto`` = True)."""
    return dict(AUTO_APPROVE)


async def run_email(email: dict[str, Any], graph, *, provider: str, model: str, thread_prefix: str = "run",
                    approver: Approver = auto_approve, emails_dir=None) -> tuple[AgentOutput, list[dict]]:
    """Run the multi-agent system on one email, approving with ``approver`` at the interrupt.

    Returns the output and the per-agent trace."""
    kwargs = {"emails_dir": emails_dir} if emails_dir else {}
    stats = CallStats()
    config = {"recursion_limit": 40,
              "configurable": {"thread_id": f"{thread_prefix}:{email['id']}", "stats": stats}}
    init = {"email_id": email["id"], "email_text": render_email(email, **kwargs),
            "has_pdf": any(a.get("content_type") == "application/pdf" or str(a.get("path", "")).lower().endswith(".pdf")
                           for a in email.get("attachments", [])),
            "revisions": 0}
    start = time.perf_counter()
    error = None
    try:
        result = await graph.ainvoke(init, config)
        while result.get("__interrupt__"):
            payload = result["__interrupt__"][0].value
            result = await graph.ainvoke(Command(resume=approver(payload)), config)
    except QuotaExhaustedError:
        raise  # the provider's quota is gone: stop the run, don't mark every email as an error
    except Exception as e:  # one bad email must not stop the run
        error = f"{type(e).__name__}: {e}"
    latency = time.perf_counter() - start
    state = (await graph.aget_state(config)).values
    out = _to_output(email["id"], state, provider=provider, model=model, latency=latency,
                     stats=stats, error=error)
    return out, state.get("trace", [])
