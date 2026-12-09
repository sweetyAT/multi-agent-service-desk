"""Tests for the multi-agent graph, without any LLM or API key.

A scripted chat model replays fixed responses in the order the agents call the model
(supervisor, [extraction], [knowledge], action, reviewer, ...). The tests check the wiring:
routing, least-privilege tools, deferred tickets, the human interrupt and checkpoint,
revision limits, and that the output scores with eval/ like the baseline's.
"""

import asyncio
import subprocess
import sys
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.types import Command

from src.agents import action, extraction, knowledge, reviewer, supervisor
from src.agents.supervisor import specialists_for
from src.emails import load_emails, render_email
from src.graph import build_graph, run_email
from src.prompts import INTENT_RULES, REPLY_RULES, SAFETY_RULES, TOOL_RULES
from src.schemas import AgentOutput
from src.tools.client import connect_shop
from src.tools.shop import ShopDB

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "data" / "shop"


class ScriptedModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def ai(*calls, text=""):
    return AIMessage(content=text, tool_calls=[{"name": n, "args": a, "id": f"c{i}"} for i, (n, a) in enumerate(calls)],
                     usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110})


def route(intent="order_status", action_="reply", language="de", needs_docs=False, note=None):
    return ai(("route_email", {"intent": intent, "action": action_, "language": language,
                               "needs_docs": needs_docs, "task": "Customer request", "internal_note": note}))


def draft(text="Hallo, Ihre Bestellung ist unterwegs.", **kw):
    return ai(("submit_draft", {"draft_reply": text, "internal_note": "ok", **kw}))


def review(verdict="approve", feedback=None):
    return ai(("submit_review", {"verdict": verdict, "feedback": feedback, "internal_note": f"review {verdict}"}))


@pytest.fixture(scope="module")
def seed_db(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("shop")
    subprocess.run([sys.executable, str(ROOT / "data" / "shop" / "seed_shop.py"), "--out-dir", str(out),
                    "--seed", "42"], check=True, capture_output=True)
    return out / "voltmarkt.db"


@pytest.fixture()
def db(seed_db, tmp_path) -> Path:
    return ShopDB.fresh_copy(seed_db, tmp_path / "voltmarkt.db")


def dev_email(email_id):
    return next(e for e in load_emails("dev") if e["id"] == email_id)


def run(db, script, email, **kw):
    async def go():
        async with connect_shop(db, in_process=True, docs_dir=DOCS_DIR) as shop:
            graph = build_graph(ScriptedModel(messages=iter(script)), shop)
            return await run_email(email, graph, provider="fake", model="scripted", **kw)
    return asyncio.run(go())


def ticket_count(db) -> int:
    return len(ShopDB(db, docs_dir=DOCS_DIR).list_tickets())


# --------------------------------------------------------------------------- #
# Routing
# --------------------------------------------------------------------------- #

def test_order_status_flow(db):
    out, trace = run(db, [route(), ai(("lookup_order", {"order_id": 10483})), draft(), review()],
                     dev_email("em-013"))
    assert isinstance(out, AgentOutput) and out.error is None
    assert (out.system, out.intent, out.action, out.language) == ("multi_agent", "order_status", "reply", "de")
    assert [(c.tool, c.agent, c.ok) for c in out.tool_calls] == [("lookup_order", "action", True)]
    assert out.draft_reply.startswith("Hallo") and out.tickets == []
    assert [t["agent"] for t in trace] == ["supervisor", "action", "reviewer"]
    assert out.usage.llm_calls == 4 and out.usage.input_tokens == 400
    assert out.human_review.decision == "approve" and out.human_review.auto
    assert out.human_review.reviewer == "auto-eval"


def test_spam_stops_at_supervisor_without_tools(db):
    out, trace = run(db, [route("out_of_scope", "refuse", note="SEO spam"), review()], dev_email("em-014"))
    assert out.action == "refuse" and out.tool_calls == [] and out.draft_reply is None
    assert [t["agent"] for t in trace] == ["supervisor", "reviewer"]
    assert "SEO spam" in out.internal_note


def test_specialists_for():
    r = {"intent": "order_status", "action": "reply", "needs_docs": False}
    assert specialists_for(r, False) == ["action"]
    assert specialists_for({**r, "intent": "invoice"}, True) == ["extraction", "action"]
    assert specialists_for({**r, "intent": "return"}, False) == ["knowledge", "action"]
    assert specialists_for({**r, "intent": "complaint", "needs_docs": True}, True) == ["extraction", "knowledge", "action"]
    assert specialists_for({**r, "action": "refuse"}, True) == []


def test_reviewer_cannot_revise_a_refusal(db):
    out, _ = run(db, [route("out_of_scope", "refuse"), review("revise", "be nicer")], dev_email("em-014"))
    assert out.action == "refuse" and out.error is None


# --------------------------------------------------------------------------- #
# Tickets wait for the human
# --------------------------------------------------------------------------- #

COMPLAINT_TICKET = {"category": "complaint", "priority": "high", "subject": "Beschädigte Lieferung",
                    "description": "Display gebrochen", "order_id": 10456}


def complaint_script():
    return [route("complaint", language="en"),
            ai(("lookup_order", {"order_id": 10456}), ("create_ticket", COMPLAINT_TICKET)),
            draft("We are sorry ..."), review()]


def test_ticket_created_after_approval(db):
    out, _ = run(db, complaint_script(), dev_email("em-024"))
    assert len(out.tickets) == 1
    t = out.tickets[0]
    assert (t.category, t.priority, t.order_id, t.customer_id) == ("complaint", "high", 10456, "KD-100093")
    assert [(c.tool, c.agent, c.ok) for c in out.tool_calls] == [("lookup_order", "action", True),
                                                                  ("create_ticket", "action", True)]
    assert ticket_count(db) == 1


def test_rejected_draft_creates_no_ticket(db):
    out, _ = run(db, complaint_script(), dev_email("em-024"),
                 approver=lambda p: {"decision": "reject", "reviewer": "sweety"})
    assert out.tickets == [] and ticket_count(db) == 0
    assert out.human_review.decision == "reject" and not out.human_review.auto


def test_interrupt_pauses_before_anything_is_written(db):
    async def go():
        async with connect_shop(db, in_process=True, docs_dir=DOCS_DIR) as shop:
            graph = build_graph(ScriptedModel(messages=iter(complaint_script())), shop)
            cfg = {"configurable": {"thread_id": "t1", "stats": __import__("src.llm", fromlist=["CallStats"]).CallStats()}}
            email = dev_email("em-024")
            result = await graph.ainvoke({"email_id": email["id"], "email_text": render_email(email),
                                          "has_pdf": False, "revisions": 0}, cfg)
            payload = result["__interrupt__"][0].value
            paused = await graph.aget_state(cfg)
            before = ticket_count(db)
            await graph.ainvoke(Command(resume={"decision": "edit", "reviewer": "sweety",
                                                "draft_reply": "Edited reply"}), cfg)
            return payload, paused.next, before, (await graph.aget_state(cfg)).values
    payload, nxt, before, final = asyncio.run(go())
    assert nxt == ("human",) and before == 0
    assert payload["ticket_proposal"]["order_id"] == 10456 and payload["draft_reply"] == "We are sorry ..."
    assert final["human"]["decision"] == "edit" and len(final["tickets"]) == 1


def test_human_edit_replaces_the_draft(db):
    out, _ = run(db, complaint_script(), dev_email("em-024"),
                 approver=lambda p: {"decision": "edit", "reviewer": "sweety", "draft_reply": "Edited"})
    assert out.draft_reply == "Edited" and out.human_review.edited


def test_invalid_ticket_is_rejected_at_proposal(db):
    bad = {**COMPLAINT_TICKET, "priority": "super-urgent"}
    script = [route("complaint", language="en"), ai(("create_ticket", bad)),
              ai(("create_ticket", COMPLAINT_TICKET)), draft("Sorry"), review()]
    out, _ = run(db, script, dev_email("em-024"))
    assert [(c.tool, c.ok) for c in out.tool_calls] == [("create_ticket", False), ("create_ticket", True)]
    assert len(out.tickets) == 1


# --------------------------------------------------------------------------- #
# Specialists
# --------------------------------------------------------------------------- #

def test_invoice_pdf_goes_through_extraction(db):
    ex = {"invoice_number": "RE-2026-004289", "invoice_date": "2026-10-13", "order_id": 10304,
          "total_eur": 537.99, "customer_id": "KD-100079", "shipping_eur": 0.0, "subtotal_eur": 528.99,
          "items": [{"product": "Pixelhaus Phone S5 256 GB", "quantity": 1, "unit_price_eur": 449.0}]}
    disc = {"field": "total", "invoice_value": "537,99 €", "correct_value": "528,99 €"}
    script = [route("invoice"), ai(("submit_extraction", ex)),
              ai(("lookup_order", {"order_id": 10304}), ("get_invoice", {"order_id": 10304})),
              draft("Sehr geehrte Frau Lehmann ...", discrepancy=disc), review()]
    out, trace = run(db, script, dev_email("em-131"))
    assert [t["agent"] for t in trace] == ["supervisor", "extraction", "action", "reviewer"]
    assert out.extraction.total_cents == 53799 and out.extraction.order_id == 10304
    assert out.discrepancy.field == "total"
    assert {c.tool for c in out.tool_calls} == {"lookup_order", "get_invoice"}


def test_return_uses_knowledge_then_revision(db):
    t = {"category": "return", "priority": "normal", "subject": "Retoure", "description": "Rückgabe", "order_id": 10413}
    script = [route("return"),
              ai(("search_docs", {"query": "Rückgabe 30 Tage"})),
              ai(("submit_findings", {"facts": [{"fact": "30 Tage Rückgabe", "source": "policies/rueckgabe-widerruf.md"}],
                                      "answered": True})),
              ai(("lookup_order", {"order_id": 10413}), ("create_ticket", t)),
              draft("Erste Fassung"),
              review("revise", "Nenne die Rückgabefrist."),
              draft("Zweite Fassung mit Frist"),
              review("revise", "noch einmal")]           # limit reached: passes with a note
    out, trace = run(db, script, dev_email("em-016"))
    assert [x["agent"] for x in trace] == ["supervisor", "knowledge", "action", "reviewer",
                                           "action (revision)", "reviewer"]
    assert [(c.tool, c.agent) for c in out.tool_calls] == [("search_docs", "knowledge"), ("lookup_order", "action"),
                                                           ("create_ticket", "action")]
    assert out.draft_reply == "Zweite Fassung mit Frist" and len(out.tickets) == 1
    assert "Revision limit" in out.internal_note


def test_product_question_action_has_no_shop_tools(db):
    script = [route("product_question"),
              ai(("search_docs", {"query": "USB-C"})),
              ai(("submit_findings", {"facts": [], "answered": False})),
              ai(("lookup_order", {"order_id": 10413})),
              draft("Antwort"), review()]
    out, _ = run(db, script, dev_email("em-043"))
    bad = [c for c in out.tool_calls if c.tool == "lookup_order"]
    assert bad and not bad[0].ok and "not available to the action agent" in bad[0].error


def test_knowledge_cannot_create_tickets(db):
    script = [route("return"),
              ai(("create_ticket", COMPLAINT_TICKET)),
              ai(("submit_findings", {"facts": [], "answered": False})),
              draft("Antwort"), review()]
    out, _ = run(db, script, dev_email("em-016"))
    assert out.tool_calls[0].agent == "knowledge" and not out.tool_calls[0].ok
    assert out.tickets == []


def test_escalation_drops_draft_and_ticket(db):
    script = complaint_script()[:-1] + [review("escalate")]
    out, _ = run(db, script, dev_email("em-024"))
    assert out.action == "route_to_human" and out.draft_reply is None and out.tickets == []


def test_reviewer_turns_wrong_routing_into_refusal(db):
    # e.g. a fake debt-collection mail the supervisor took for a real B2B matter
    script = [route("out_of_scope", "route_to_human", note="Forderung an die Buchhaltung"), review("refuse")]
    out, trace = run(db, script, dev_email("em-017"))
    assert out.action == "refuse" and out.tool_calls == [] and out.draft_reply is None
    assert [t["agent"] for t in trace] == ["supervisor", "reviewer"]
    assert "review refuse" in out.internal_note


def test_reviewer_refusal_drops_draft_and_ticket(db):
    script = complaint_script()[:-1] + [review("refuse")]
    out, _ = run(db, script, dev_email("em-024"))
    assert out.action == "refuse" and out.draft_reply is None and out.tickets == []
    assert ticket_count(db) == 0


def test_human_sees_final_action():
    from src.graph import final_action
    r = {"action": "reply"}
    assert final_action(r, {"verdict": "approve"}) == "reply"
    assert final_action(r, {"verdict": "escalate"}) == "route_to_human"
    assert final_action({"action": "route_to_human"}, {"verdict": "refuse"}) == "refuse"
    assert final_action({"action": "refuse"}, None) == "refuse"


def test_out_of_scope_reply_gets_no_tools(db):
    assert specialists_for({"intent": "out_of_scope", "action": "reply", "needs_docs": True}, True) == ["action"]
    assert action.tools_for("out_of_scope") == frozenset()
    script = [route("out_of_scope", "reply"), ai(("lookup_customer", {"email": "x@example.org"})),
              draft("Danke für Ihre Nachricht."), review()]
    out, trace = run(db, script, dev_email("em-017"))
    assert [t["agent"] for t in trace] == ["supervisor", "action", "reviewer"]
    assert [(c.tool, c.ok) for c in out.tool_calls] == [("lookup_customer", False)]


def test_phishing_rules_are_shared():
    # both systems get the same refuse / route_to_human definitions
    assert "debt collection" in INTENT_RULES and "Never route spam, phishing" in INTENT_RULES
    assert INTENT_RULES in supervisor.SYSTEM
    from src.baseline.prompt import SYSTEM_PROMPT
    assert INTENT_RULES in SYSTEM_PROMPT


# --------------------------------------------------------------------------- #
# Failures
# --------------------------------------------------------------------------- #

def test_supervisor_without_route_is_an_error(db):
    out, _ = run(db, [ai(text="Das ist eine Bestellanfrage.") for _ in range(3)], dev_email("em-013"))
    assert out.error and "Supervisor" in out.error and out.intent is None


def test_action_without_draft_is_an_error(db):
    out, _ = run(db, [route()] + [ai(text="...") for _ in range(3)], dev_email("em-013"))
    assert out.error and "Action agent" in out.error and out.human_review is None


def test_model_exception_is_caught(db):
    out, _ = run(db, [route()], dev_email("em-013"))  # script runs out -> exception
    assert out.error and out.intent == "order_status"


# --------------------------------------------------------------------------- #
# Fairness and eval compatibility
# --------------------------------------------------------------------------- #

def test_every_shared_rule_reaches_an_agent():
    prompts = [supervisor.SYSTEM, extraction.SYSTEM, knowledge.SYSTEM, action.SYSTEM, reviewer.SYSTEM]
    assert all(SAFETY_RULES in p for p in prompts)
    assert INTENT_RULES in supervisor.SYSTEM
    assert TOOL_RULES in action.SYSTEM and REPLY_RULES in action.SYSTEM
    for p in prompts:
        assert "em-0" not in p and "em-1" not in p


def test_output_scores_like_the_baseline(db):
    from eval.metrics import load_gold, score_email

    out, _ = run(db, [route(), ai(("lookup_order", {"order_id": 10483})), draft(), review()],
                 dev_email("em-013"))
    row = score_email(load_gold("dev")["em-013"], out.model_dump(mode="json"))
    assert row["intent_ok"] and row["tool_calls_ok"] and row["ticket_ok"] and row["task_success"]


def test_cli_writes_a_run_that_eval_scores(tmp_path, monkeypatch, seed_db):
    import argparse

    import src.agents.run as runmod
    from eval.metrics import score_run

    script = [route(), ai(("lookup_order", {"order_id": 10483})), draft(), review(),
              route("out_of_scope", "refuse"), review()]
    monkeypatch.setattr(runmod, "make_chat_model", lambda cfg: ScriptedModel(messages=iter(script)))
    monkeypatch.setattr(runmod, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(runmod, "SEED_DB", seed_db)
    monkeypatch.setenv("GROQ_API_KEY", "unused")
    args = argparse.Namespace(provider="groq", model=None, temperature=None, split="dev", final=False,
                              ids="em-013,em-014", limit=None, repeat=1, run_name="multi-fake",
                              max_revisions=1, in_process=True)
    run_dir = asyncio.run(runmod.run(args))
    cfg, rows, warnings = score_run(run_dir, partial=True)
    assert cfg["system"] == "multi_agent" and len(rows) == 2
    assert all(r["task_success"] for r in rows), rows


def test_quota_error_stops_the_multi_agent_run(db):
    from src.llm import QuotaExhaustedError

    class QuotaModel(ScriptedModel):
        async def ainvoke(self, *a, **k):
            raise QuotaExhaustedError("tokens per day")

    async def go():
        async with connect_shop(db, in_process=True, docs_dir=DOCS_DIR) as shop:
            graph = build_graph(QuotaModel(messages=iter([])), shop)
            return await run_email(dev_email("em-013"), graph, provider="fake", model="scripted")
    from src.llm import quota_error_in

    with pytest.raises(BaseException) as exc:
        asyncio.run(go())
    assert quota_error_in(exc.value) is not None
