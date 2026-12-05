# Single-agent baseline

One LangGraph tool-calling agent that holds all five shop tools. It is the control
group for the multi-agent system: same model, same tools, same business rules
(`src/prompts.py`), same output schema (`AgentOutput` in `src/schemas.py`).

```
START -> agent -> tools -> agent -> ... -> END
          |  no tool call: nudge once or twice to call submit_answer
          ends when submit_answer validates, or after 10 model calls
```

* **Tools over MCP.** `src/tools/client.py` starts `python -m src.tools.server` (stdio) and
  hands the model the server's own tool schemas. `--in-process` runs the same MCP server
  inside the process (faster, same protocol).
* **Structured result via a tool.** The agent finishes by calling `submit_answer`
  (intent, action, language, draft reply, internal note, invoice extraction, discrepancy).
  A tool call works the same on Groq and Bedrock; invalid arguments go back to the model.
* **Recorded, not self-reported.** `tool_calls` and `tickets` in the output are what the
  MCP server actually executed, so the eval scores real actions.
* **PDF attachments** are converted to text with pypdf and put into the prompt inside
  `<attachment>` tags, marked as untrusted together with the email.
* **No leakage.** `src/emails.py` refuses `data/emails/gold/` and the test split
  (`--final` unlocks it for the one final run). The runner never reads gold.

## Run

```bash
cp .env.example .env                                   # GROQ_API_KEY=...  (never commit .env)
python -m src.baseline.run                             # 30 dev emails, provider from .env
python -m src.baseline.run --ids em-013,em-001         # a few emails
python -m src.baseline.run --provider bedrock --repeat 3
```

Each run writes `eval/runs/<name>/` (git-ignored): `predictions.jsonl` (one
`AgentOutput` per email), `traces.jsonl` (full message history), `config.json`, and
`shop.db`, a fresh copy of the shop database that holds only this run's tickets.

## Providers

| `--provider` | Default model | Needs |
|---|---|---|
| `groq` | `openai/gpt-oss-120b` | `GROQ_API_KEY` |
| `bedrock` | `openai.gpt-oss-120b-1:0` | AWS credentials, `AWS_REGION` with the model enabled |

Override with `--model` or `LLM_MODEL`. Both systems must be compared on the same model.
