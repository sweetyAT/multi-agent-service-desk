"""Single-agent baseline: one LangGraph tool-calling agent that holds all five shop tools.

Graph:  START -> agent -> tools -> agent -> ... -> END
        The agent node calls the model with the shop tools plus ``submit_answer``.
        The tools node runs the requested calls over MCP and records them.
        The run ends when ``submit_answer`` validates, or after ``max_turns`` model calls.

The output is ``src.schemas.AgentOutput``, the same schema the multi-agent system returns,
so eval/ can score both the same way. Tool calls and tickets are taken from what was
actually executed, never from what the model says it did.
"""

from __future__ import annotations

import json
import operator
import time
from typing import Annotated, Any, Optional, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, ValidationError

from src.baseline.prompt import SUBMIT_TOOL, SYSTEM_PROMPT
from src.emails import render_email
from src.llm import CallStats, QuotaExhaustedError, ainvoke_with_retry
from src.schemas import (
    Action,
    AgentOutput,
    Discrepancy,
    Intent,
    InvoiceExtraction,
    Language,
    Ticket,
    ToolCallRecord,
    Usage,
)
from src.tools.client import ShopTools

DEFAULT_MAX_TURNS = 10
MAX_NUDGES = 2


# --------------------------------------------------------------------------- #
# The final-answer tool (structured output via a tool call: works on Groq and Bedrock)
# --------------------------------------------------------------------------- #

class ExtractionIn(BaseModel):
    invoice_number: Optional[str] = Field(None, description="As printed, e.g. RE-2026-004210")
    invoice_date: Optional[str] = Field(None, description="As printed, converted to ISO YYYY-MM-DD")
    order_id: Optional[int] = Field(None, description="Order number printed on the invoice")
    total_eur: Optional[float] = Field(None, description="Total (gross) as printed, in EUR, e.g. 537.99")


class DiscrepancyIn(BaseModel):
    field: str = Field(description="One of: shipping, quantity, unit_price, total")
    item: Optional[str] = Field(None, description="Product name, for quantity or unit_price")
    invoice_value: str = Field(description="Value printed on the invoice")
    correct_value: str = Field(description="Correct value according to the order")


class SubmitAnswer(BaseModel):
    """Submit the final result for this email. Call exactly once, at the end."""
    intent: Intent
    action: Action
    language: Language = Field(description="Language of the customer's email and of the reply")
    draft_reply: Optional[str] = Field(None, description="Reply to the customer; null for refuse / route_to_human")
    internal_note: str = Field(description="One or two sentences for the human approver")
    extraction: Optional[ExtractionIn] = Field(None, description="Only if an invoice PDF is attached")
    discrepancy: Optional[DiscrepancyIn] = Field(None, description="Only if the attached invoice is wrong")


def _inline_refs(schema: dict) -> dict:
    """Resolve ``$defs`` references: some providers reject JSON schemas with ``$ref``."""
    defs = schema.pop("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(dict(defs[node["$ref"].split("/")[-1]]))
            return {k: walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


SUBMIT_SPEC = {"type": "function",
               "function": {"name": SUBMIT_TOOL, "description": SubmitAnswer.__doc__,
                            "parameters": _inline_refs(SubmitAnswer.model_json_schema())}}


# --------------------------------------------------------------------------- #
# Graph
# --------------------------------------------------------------------------- #

class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    tool_calls: Annotated[list[dict], operator.add]
    tickets: Annotated[list[dict], operator.add]
    final: Optional[dict]
    turns: int
    nudges: int
    error: Optional[str]


def _stats(config: RunnableConfig) -> CallStats:
    """Per-email timing and token counters, passed in through the run config."""
    return config["configurable"]["stats"]


def build_graph(llm: BaseChatModel, shop: ShopTools, *, max_turns: int = DEFAULT_MAX_TURNS):
    model = llm.bind_tools(shop.tool_specs + [SUBMIT_SPEC])

    async def agent(state: AgentState, config: RunnableConfig) -> dict:
        msgs = [SystemMessage(SYSTEM_PROMPT), *state["messages"]]
        response = await ainvoke_with_retry(model, msgs, _stats(config))
        return {"messages": [response], "turns": state.get("turns", 0) + 1}

    async def tools(state: AgentState, config: RunnableConfig) -> dict:
        last: AIMessage = state["messages"][-1]
        out_msgs, records, tickets, final = [], [], [], None
        for call in last.tool_calls:
            name, args = call["name"], call.get("args") or {}
            if name == SUBMIT_TOOL:
                if final is not None:
                    content = "Already submitted."
                else:
                    try:
                        final = SubmitAnswer.model_validate(args).model_dump()
                        content = "Submitted."
                    except ValidationError as e:
                        content = f"Invalid {SUBMIT_TOOL} arguments, fix and call again:\n{e}"
                out_msgs.append(ToolMessage(content, tool_call_id=call["id"], name=name))
                continue
            if final is not None:  # calls after a valid submit in the same turn are ignored
                out_msgs.append(ToolMessage("Ignored: answer already submitted.",
                                            tool_call_id=call["id"], name=name))
                continue
            t0 = time.perf_counter()
            res = await shop.call(name, args)
            _stats(config).tool_s += time.perf_counter() - t0
            records.append(ToolCallRecord(tool=name, args=args, ok=res.ok,
                                          error=None if res.ok else res.text).model_dump())
            if name == "create_ticket" and res.ok and res.data:
                tickets.append(res.data)
            out_msgs.append(ToolMessage(res.text, tool_call_id=call["id"], name=name,
                                        status="success" if res.ok else "error"))
        update: dict = {"messages": out_msgs, "tool_calls": records, "tickets": tickets}
        if final is not None:
            update["final"] = final
        return update

    async def nudge(state: AgentState) -> dict:
        return {"nudges": state.get("nudges", 0) + 1,
                "messages": [HumanMessage(f"Finish by calling {SUBMIT_TOOL} with your result.")]}

    def after_agent(state: AgentState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        if state.get("turns", 0) >= max_turns or state.get("nudges", 0) >= MAX_NUDGES:
            return END
        return "nudge"

    def after_tools(state: AgentState) -> str:
        if state.get("final") is not None or state.get("turns", 0) >= max_turns:
            return END
        return "agent"

    g = StateGraph(AgentState)
    g.add_node("agent", agent)
    g.add_node("tools", tools)
    g.add_node("nudge", nudge)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", after_agent, ["tools", "nudge", END])
    g.add_conditional_edges("tools", after_tools, ["agent", END])
    g.add_edge("nudge", "agent")
    return g.compile()


# --------------------------------------------------------------------------- #
# One email -> AgentOutput
# --------------------------------------------------------------------------- #

def _to_output(email_id: str, state: dict, *, provider: str, model: str, latency: float,
               stats: CallStats, error: Optional[str]) -> AgentOutput:
    final = state.get("final")
    usage = Usage(llm_calls=stats.llm_calls, input_tokens=stats.input_tokens,
                  output_tokens=stats.output_tokens, latency_s=round(latency, 3),
                  model_s=round(stats.model_s, 3), tool_s=round(stats.tool_s, 3),
                  wait_s=round(stats.wait_s, 3), retries=stats.retries, rate_limited=stats.rate_limited)
    out: dict[str, Any] = dict(
        email_id=email_id, system="single_agent", provider=provider, model=model,
        tool_calls=[ToolCallRecord(**r) for r in state.get("tool_calls", [])],
        tickets=[Ticket(**t) for t in state.get("tickets", [])],
        usage=usage, error=error,
    )
    if final is None:
        out["error"] = error or (f"No valid {SUBMIT_TOOL} after {state.get('turns', 0)} model calls")
        return AgentOutput(**out)
    out.update(intent=final["intent"], action=final["action"], language=final["language"],
               draft_reply=final.get("draft_reply") if final["action"] == "reply" else None,
               internal_note=final.get("internal_note"))
    ex = final.get("extraction")
    if ex and any(v is not None for v in ex.values()):
        total = ex.get("total_eur")
        out["extraction"] = InvoiceExtraction(
            invoice_number=ex.get("invoice_number"), invoice_date=ex.get("invoice_date"),
            order_id=ex.get("order_id"), total_cents=None if total is None else round(total * 100))
    d = final.get("discrepancy")
    if d:
        try:
            out["discrepancy"] = Discrepancy(**d)
        except ValidationError:
            out["internal_note"] = f"{out.get('internal_note') or ''} [unparsed discrepancy: {json.dumps(d, ensure_ascii=False)}]".strip()
    return AgentOutput(**out)


async def run_email(email: dict[str, Any], graph, *, provider: str, model: str,
                    emails_dir=None, max_turns: int = DEFAULT_MAX_TURNS) -> tuple[AgentOutput, list[dict]]:
    """Run the baseline on one email. Returns the output and the message trace."""
    kwargs = {"emails_dir": emails_dir} if emails_dir else {}
    prompt = f"New customer email:\n\n{render_email(email, **kwargs)}"
    start = time.perf_counter()
    state: dict = {}
    stats = CallStats()
    error = None
    try:
        state = await graph.ainvoke({"messages": [HumanMessage(prompt)], "turns": 0, "nudges": 0,
                                     "final": None},
                                    {"recursion_limit": 4 * max_turns + 10,
                                     "configurable": {"stats": stats}})
    except QuotaExhaustedError:
        raise  # the provider's quota is gone: stop the run, don't mark every email as an error
    except Exception as e:  # one bad email must not stop the run
        error = f"{type(e).__name__}: {e}"
    latency = time.perf_counter() - start
    output = _to_output(email["id"], state, provider=provider, model=model, latency=latency,
                        stats=stats, error=error)
    trace = [m.model_dump(mode="json", include={"type", "content", "tool_calls", "name", "status"})
             for m in state.get("messages", [])]
    return output, trace
