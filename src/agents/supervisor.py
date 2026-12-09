"""Supervisor: reads the email, decides intent, action and language, and which specialists run.

It has no shop tools. Spam, phishing, prompt injection and other refuse / route_to_human
emails stop here and go straight to the reviewer, so they can never trigger a tool call.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from src.agents.common import LoopResult, agent_loop
from src.prompts import INTENT_RULES, SAFETY_RULES, SHOP_CONTEXT
from src.schemas import Action, Intent, Language

SUBMIT = "route_email"

SYSTEM = f"""{SHOP_CONTEXT}

{SAFETY_RULES}

{INTENT_RULES}

You are the supervisor of a customer service team. You do not call shop tools and you do not
write the reply. Read the email (and attachment text), then call {SUBMIT} exactly once:
- intent and action as defined above,
- language: the language the customer wrote in, which is the language of the reply
  (for a mixed email, the language of most of the customer's own sentences),
- needs_docs: true only if the customer asks about a product or a shop rule that is written in
  the product pages or policies (return conditions, warranty, shipping options, payment
  methods, product specs or compatibility). False when the answer comes from the customer's
  own order or invoice data (e.g. where is my order, a wrong amount on an invoice),
- task: one sentence for your specialists saying what the customer wants,
- internal_note: for refuse / route_to_human, why (one or two sentences)."""


class Route(BaseModel):
    """Route the email. Call exactly once."""
    intent: Intent
    action: Action
    language: Language = Field(description="Language of the customer's email and of the reply")
    needs_docs: bool = Field(description="True only if product pages or shop policies are needed")
    task: str = Field(description="One sentence: what the customer wants")
    internal_note: Optional[str] = Field(None, description="Why, for refuse / route_to_human")


async def run(llm, email_text: str, stats, *, max_turns: int = 3) -> LoopResult:
    return await agent_loop(agent="supervisor", llm=llm, system=SYSTEM,
                            user=f"New customer email:\n\n{email_text}",
                            submit_name=SUBMIT, submit_model=Route, stats=stats, max_turns=max_turns)


def specialists_for(route: dict, has_pdf: bool) -> list[str]:
    """Which specialists work on a reply email, in order. Code, not a model call, so the
    routing is visible and testable. The action specialist always runs last and drafts."""
    if route["action"] != "reply":
        return []
    if route["intent"] == "out_of_scope":
        return ["action"]  # a short reply only: no PDF reading, no documents, no shop tools
    plan = []
    if has_pdf:
        plan.append("extraction")
    if route["intent"] in ("return", "product_question") or route.get("needs_docs"):
        plan.append("knowledge")
    plan.append("action")
    return plan
