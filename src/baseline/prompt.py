"""System prompt of the single-agent baseline: all shared rules in one prompt."""

from src.prompts import SHOP_RULES

SUBMIT_TOOL = "submit_answer"

SYSTEM_PROMPT = f"""{SHOP_RULES}

How to work:
1. Read the email (and attachment text). Decide intent and action.
2. If the action is reply, call the shop tools you need, one step at a time.
3. Finish by calling {SUBMIT_TOOL} exactly once with intent, action, language, the draft reply,
   a short internal note for the human approver, and for invoice PDFs the extracted fields
   and any discrepancy. Do not write the answer as plain text; always use {SUBMIT_TOOL}."""
