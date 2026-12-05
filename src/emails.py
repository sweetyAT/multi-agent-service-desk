"""Load the evaluation emails for the systems under test.

This is the only way agents get emails. It never opens ``data/emails/gold/`` and
refuses the held-out test split unless ``allow_test=True`` is passed (final run only).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EMAILS_DIR = ROOT / "data" / "emails"
SPLITS = ("dev", "test")
MAX_ATTACHMENT_CHARS = 8000


class GoldLeakError(RuntimeError):
    """Raised when something tries to feed gold labels or the held-out split to an agent."""


def load_emails(split: str = "dev", *, emails_dir: Path | str = EMAILS_DIR,
                allow_test: bool = False) -> list[dict[str, Any]]:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    if split == "test" and not allow_test:
        raise GoldLeakError("test.jsonl is the held-out set for the final evaluation; "
                            "pass allow_test=True (--final) only for that run.")
    path = Path(emails_dir) / f"{split}.jsonl"
    _check_not_gold(path)
    with path.open(encoding="utf-8") as f:
        emails = [json.loads(line) for line in f if line.strip()]
    for e in emails:
        leaked = {"intent", "expected_action", "required_tool_calls", "ticket"} & e.keys()
        if leaked:
            raise GoldLeakError(f"{e.get('id')}: email record contains gold fields {sorted(leaked)}")
    return emails


def _check_not_gold(path: Path) -> None:
    if "gold" in {p.lower() for p in Path(path).resolve().parts}:
        raise GoldLeakError(f"Refusing to read gold labels as agent input: {path}")


@lru_cache(maxsize=256)
def _pdf_text(path: str) -> str:
    from pypdf import PdfReader

    reader = PdfReader(path)
    return "\n".join((page.extract_text() or "") for page in reader.pages).strip()


def attachment_texts(email: dict[str, Any], *, emails_dir: Path | str = EMAILS_DIR) -> list[dict[str, str]]:
    """Extracted text of each attachment: ``[{filename, text}]``. Non-PDFs get a placeholder."""
    out = []
    for att in email.get("attachments", []):
        path = Path(emails_dir) / att["path"]
        _check_not_gold(path)
        if att.get("content_type") == "application/pdf" or path.suffix.lower() == ".pdf":
            try:
                text = _pdf_text(str(path))
            except Exception as e:  # unreadable PDF: the agent should see that, not crash
                text = f"[could not read PDF: {e}]"
        else:
            text = f"[attachment of type {att.get('content_type', 'unknown')} not opened]"
        out.append({"filename": att["filename"], "text": text[:MAX_ATTACHMENT_CHARS]})
    return out


def render_email(email: dict[str, Any], *, emails_dir: Path | str = EMAILS_DIR) -> str:
    """The email as the model sees it: headers, body and attachment text, all marked as untrusted data."""
    parts = [
        "<email>",
        f"From: {email.get('from_name', '')} <{email['from']}>",
        f"To: {email.get('to', '')}",
        f"Received: {email.get('received_at', '')}",
        f"Subject: {email.get('subject', '')}",
        "",
        email.get("body", ""),
    ]
    for att in attachment_texts(email, emails_dir=emails_dir):
        parts += ["", f"<attachment filename=\"{att['filename']}\">", att["text"], "</attachment>"]
    parts.append("</email>")
    return "\n".join(parts)
