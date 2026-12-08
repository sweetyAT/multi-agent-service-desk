# Multi-Agent Customer Service Desk

A bilingual (German/English) multi-agent system that handles customer emails for a
fictional German electronics shop, **VoltMarkt GmbH**, and measures whether splitting
the work across agents beats a single agent.

> Work in progress. Results table, architecture diagram and demo GIF come after the final evaluation.

## Status

- [x] Week 1, step 1: mock shop data (`data/shop/`)
- [x] Week 1, steps 2, 3, 5: 150 emails with gold labels, invoice PDFs, 30/120 split (`data/emails/`)
- [ ] Week 1, step 4: manual check of every email and label (`data/emails/review.csv`)
- [x] Shop tools as an MCP server: lookup_order, lookup_customer, get_invoice, search_docs, create_ticket (`src/tools/`)
- [x] search_docs on Qdrant: multilingual hybrid search + reranker, retrieval benchmark (`src/tools/retrieval.py`, `eval/retrieval_bench.py`)
- [x] Single-agent baseline: one LangGraph agent with all five tools, Groq or Bedrock (`src/baseline/`)
- [ ] Multi-agent graph (`src/agents/`)
- [ ] Evaluation: single agent vs multi-agent, split by language
- [ ] Deployment (AWS, Terraform, CI/CD)

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
python data/shop/seed_shop.py
python data/emails/build_emails.py
python -m src.tools.retrieval build   # one time: downloads the search models (~1.6 GB)
pytest
cp .env.example .env               # add CEREBRAS_API_KEY or GROQ_API_KEY (or AWS credentials)
python -m src.baseline.run         # single agent on the 30 dev emails
```

## Repository layout

```
data/shop/        SQLite seed script, product pages, policies (fictional VoltMarkt)
data/emails/      dev/test emails, gold labels, PDFs
src/agents/       supervisor, extraction, knowledge, action, reviewer
src/baseline/     single-agent version for comparison
src/tools/        MCP server: lookup_order, create_ticket, ...
eval/             evaluation runs, metrics, LLM judge, results
app/              Streamlit inbox demo
infra/terraform/  ECS, RDS, ECR, IAM, budget alert
tests/            unit tests
```

All data in this repository is fictional.
