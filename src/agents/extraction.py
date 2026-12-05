"""Extraction specialist: reads an attached invoice PDF into typed fields. No shop tools.

It reports what is printed, not what is correct; the action specialist compares the
printed values with the order and the shop's invoice.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from src.agents.common import LoopResult, agent_loop
from src.baseline.agent import ExtractionIn
from src.prompts import SAFETY_RULES, SHOP_CONTEXT

SUBMIT = "submit_extraction"

SYSTEM = f"""{SHOP_CONTEXT}

{SAFETY_RULES}

You are the document extraction specialist. Read the invoice in the <attachment> of the
email and copy its fields exactly as printed. Do not correct or calculate anything, and do
not use values from the email body for the invoice fields. Convert dates to ISO (YYYY-MM-DD)
and amounts to EUR numbers (e.g. "537,99 €" -> 537.99). Leave a field null if it is not printed.
Call {SUBMIT} exactly once."""


class PrintedItem(BaseModel):
    product: str
    quantity: int
    unit_price_eur: float


class Extraction(ExtractionIn):
    """Submit the fields printed on the attached invoice. Call exactly once."""
    customer_id: Optional[str] = Field(None, description="Customer number as printed, e.g. KD-100079")
    items: list[PrintedItem] = Field(default_factory=list, description="Line items as printed")
    shipping_eur: Optional[float] = Field(None, description="Shipping cost as printed")
    subtotal_eur: Optional[float] = Field(None, description="Subtotal as printed")


async def run(llm, email_text: str, stats, *, max_turns: int = 3) -> LoopResult:
    return await agent_loop(agent="extraction", llm=llm, system=SYSTEM,
                            user=f"Customer email with attachment:\n\n{email_text}",
                            submit_name=SUBMIT, submit_model=Extraction, stats=stats, max_turns=max_turns)
