# Multi-agent system

A supervisor routes each email to up to three specialists, a reviewer checks the draft, and a
human approves it before anything is written to the shop. Wiring, checkpoints and the
interrupt are in `src/graph.py`; one module per agent here.

```
START -> supervisor --(refuse / route_to_human: no tools)-----------> reviewer
              |                                                         ^
              +-> [extraction] -> [knowledge] -> action ----------------+
                   PDF attached   docs needed    orders, invoices,      |
                                                 ticket proposal, draft |
                                  action <-- revise (at most once) -----+
reviewer -> human (interrupt) -> commit (creates the ticket) -> END
```

| Agent | Tools | Prompt sections from `src/prompts.py` | Output (submit tool) |
|---|---|---|---|
| supervisor | none | context, safety, intents | `route_email`: intent, action, language, needs_docs, task |
| extraction | none | context, safety | `submit_extraction`: fields printed on the invoice PDF |
| knowledge | `search_docs` | context, safety | `submit_findings`: facts with source file |
| action | `lookup_order`, `lookup_customer`, `get_invoice`, `create_ticket` (none for product questions or out-of-scope emails) | context, safety, tools, reply | `submit_draft`: reply, note, discrepancy |
| reviewer | none | context, safety, tools, reply | `submit_review`: approve / revise / escalate / refuse |

Design decisions, each one a difference from the baseline that the evaluation measures:

* **Routing is code after one model call.** The supervisor classifies; `specialists_for` picks
  the specialists (extraction if a PDF is attached, knowledge for returns, product questions or
  when the supervisor says docs are needed, action always last). Refused and routed emails
  never reach an agent with tools.
* **Least privilege.** Each agent is bound only to its tools; a call to any other tool is
  refused and recorded (with `agent`), so it still counts as a forbidden call in the eval.
* **Two safety checks.** The reviewer re-checks every refusal and routing: it can turn a wrong
  routing to a human into a refusal (`refuse`), and should not escalate phishing just because
  it sounds urgent or threatens legal steps. Found on dev: the team picked the wrong action
  for a German fake debt-collection email (em-017): the supervisor refused it, but the
  reviewer agreed it was phishing and still chose `escalate`, which turned it into a routing.
* **Tickets wait for the human.** `create_ticket` is validated and kept as a proposal; the
  `commit` node creates it over MCP after approval. A rejected draft writes nothing.
* **Language is decided once** by the supervisor and handed to the action agent and reviewer.
* **Same rules, same model, same tools, same output.** Every section of the shared rules reaches
  an agent (tested), the model comes from `src/llm.py`, tools go through `src/tools/client.py`,
  and the result is the baseline's `AgentOutput` plus `human_review`.

## Run

```powershell
python -m src.agents.run --ids em-013,em-014,em-131    # a few dev emails first
python -m src.agents.run                               # all 30 dev emails
python -m eval.score eval/runs/<multi-run>
python -m eval.score compare eval/runs/<baseline-run> eval/runs/<multi-run>
```

The human step is approved automatically in evaluation runs and recorded as
`human_review: {decision: approve, reviewer: auto-eval, auto: true}`. `traces.jsonl` holds
each agent's messages, turns and tokens, to see where cost and latency go.

Checkpoints use LangGraph's in-memory saver per email (`thread_id = <run>:<email id>`); the
API in Week 3 swaps in the Postgres checkpointer and resumes the interrupt from
`POST /drafts/{id}/approve`.
