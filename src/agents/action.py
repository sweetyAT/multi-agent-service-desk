"""Action specialist: looks up orders, customers and invoices, proposes a ticket, drafts the reply.

It is the only agent with the order and ticket tools. It gets the supervisor's routing,
the extraction and the knowledge findings as context. ``create_ticket`` is only proposed
here; the ticket is created after the human approves (``src/graph.py``).
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from src.agents.common import LoopResult, ToolRunner, agent_loop, dumps
from src.baseline.agent import DiscrepancyIn
from src.prompts import REPLY_RULES, SAFETY_RULES, SHOP_CONTEXT, TOOL_RULES

SUBMIT = "submit_draft"
SHOP_TOOLS = frozenset({"lookup_order", "lookup_customer", "get_invoice", "create_ticket"})
# Least privilege: product questions are answered from the documents alone, and an
# out-of-scope email never gets a shop tool (SAFETY_RULES: no tools for spam or phishing).
TOOLS_BY_INTENT = {"product_question": frozenset(), "out_of_scope": frozenset()}
LANG_NAME = {"de": "German", "en": "English"}

SYSTEM = f"""{SHOP_CONTEXT}

{SAFETY_RULES}

{TOOL_RULES}

{REPLY_RULES}

You are the action specialist. The supervisor has already classified the email. The knowledge
specialist has already searched the product pages and policies (search_docs); use its findings
for product and policy facts. The extraction specialist has already read any attached invoice.
Call the shop tools you need, one step at a time, then call {SUBMIT} exactly once with the
draft reply, a short internal note for the human approver, and for an attached invoice the
first field that differs from the order (or null if it is correct)."""


class Draft(BaseModel):
    """Submit the draft reply. Call exactly once (again after reviewer feedback)."""
    draft_reply: str = Field(description="Reply to the customer, in the language you were given")
    internal_note: str = Field(description="One or two sentences for the human approver")
    discrepancy: Optional[DiscrepancyIn] = Field(None, description="Only if the attached invoice is wrong")


def tools_for(intent: str) -> frozenset[str]:
    return TOOLS_BY_INTENT.get(intent, SHOP_TOOLS)


def brief(route: dict, extraction: Optional[dict], findings: Optional[dict], email_text: str) -> str:
    parts = [f"Intent: {route['intent']}. Task: {route['task']}",
             f"Write the reply in {LANG_NAME[route['language']]}."]
    if extraction is not None:
        parts.append(f"Extraction specialist (fields printed on the attached invoice):\n{dumps(extraction)}")
    if findings is not None:
        parts.append(f"Knowledge specialist (facts from product pages and policies):\n{dumps(findings)}")
    parts.append(f"Customer email:\n\n{email_text}")
    return "\n\n".join(parts)


async def run(llm, route: dict, extraction: Optional[dict], findings: Optional[dict], email_text: str,
              runner: ToolRunner, stats, *, max_turns: int = 8) -> LoopResult:
    return await agent_loop(agent="action", llm=llm, system=SYSTEM,
                            user=brief(route, extraction, findings, email_text),
                            submit_name=SUBMIT, submit_model=Draft, stats=stats, runner=runner,
                            allowed=tools_for(route["intent"]), max_turns=max_turns)


async def revise(llm, route: dict, history, feedback: str, runner: ToolRunner, stats, *,
                 max_turns: int = 4) -> LoopResult:
    user = (f"The reviewer asked for changes:\n{feedback}\n\n"
            f"Fix the draft (call tools only if facts are missing) and call {SUBMIT} again.")
    return await agent_loop(agent="action", llm=llm, system=SYSTEM, user=user, submit_name=SUBMIT,
                            submit_model=Draft, stats=stats, runner=runner,
                            allowed=tools_for(route["intent"]), max_turns=max_turns, history=history)
