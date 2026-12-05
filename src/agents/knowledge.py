"""Knowledge specialist: finds the product and policy facts the reply needs (search_docs only)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.agents.common import LoopResult, ToolRunner, agent_loop
from src.prompts import SAFETY_RULES, SHOP_CONTEXT

SUBMIT = "submit_findings"
TOOLS = frozenset({"search_docs"})

SYSTEM = f"""{SHOP_CONTEXT}

{SAFETY_RULES}

You are the knowledge specialist. Find the facts from VoltMarkt's product pages and shop
policies that are needed to answer the customer (returns and the 30-day return window with
its exceptions, warranty, shipping, payment, product specs and compatibility).
- Use search_docs; the documents are German, so German keywords work best. Search again
  with other words if the first hits do not answer the question (at most 3 searches).
- Report only what the documents say, with the source file. Do not answer from memory.
- You do not look up orders or customers and you do not write the reply.
Call {SUBMIT} exactly once."""


class Fact(BaseModel):
    fact: str = Field(description="One fact from the documents, in English or German")
    source: str = Field(description="Source file, e.g. policies/rueckgabe-widerruf.md")


class Findings(BaseModel):
    """Submit the facts you found. Call exactly once."""
    facts: list[Fact] = Field(default_factory=list)
    answered: bool = Field(description="True if the documents answer the customer's question")
    missing: str | None = Field(None, description="What the documents do not say, if anything")


async def run(llm, email_text: str, task: str, runner: ToolRunner, stats, *, max_turns: int = 5) -> LoopResult:
    user = f"Task from the supervisor: {task}\n\nCustomer email:\n\n{email_text}"
    return await agent_loop(agent="knowledge", llm=llm, system=SYSTEM, user=user, submit_name=SUBMIT,
                            submit_model=Findings, stats=stats, runner=runner, allowed=TOOLS,
                            max_turns=max_turns)
