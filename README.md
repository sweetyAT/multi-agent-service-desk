# Multi-Agent Customer Service Desk

A bilingual (German/English) multi-agent system that handles customer emails for a
fictional German electronics shop, **VoltMarkt GmbH**, and measures whether splitting
the work across agents beats a single agent.

> Work in progress. Results table, architecture diagram and demo GIF come after the final evaluation.

## How the team works

Steps 2 and 3 run only when needed; spam and phishing skip straight from 1 to 5.

```mermaid
flowchart TD
    email(["Customer email (German or English)"]) --> sup

    sup["<b>1. Supervisor</b><br/>intent, language, which specialists<br/>no tools"]
    ext["<b>2. Extraction</b><br/>reads attached invoice PDF<br/>no tools"]
    kno["<b>3. Knowledge</b><br/>finds policy and product facts"]
    act["<b>4. Action</b><br/>checks orders and invoices,<br/>drafts reply, proposes ticket"]
    rev["<b>5. Reviewer</b><br/>checks facts, language, safety<br/>no tools"]
    hum["<b>6. Human approval</b><br/>approve or edit"]
    com["<b>7. Commit</b><br/>creates ticket after approval"]
    done(["Result: reply, refuse or route to human"])

    sup -- "if PDF attached" --> ext
    sup -- "if docs needed" --> kno
    sup -- "reply" --> act
    sup -- "spam, phishing,<br/>needs a human" --> rev
    ext --> kno
    ext --> act
    kno --> act
    act --> rev
    rev -- "revise (max 1x)" --> act
    rev -- "approve, escalate<br/>or refuse" --> hum
    hum --> com --> done

    subgraph mcp ["MCP tool server"]
        db[("SQLite shop<br/>orders, customers, invoices")]
        qd[("Qdrant hybrid search<br/>policies, product pages")]
    end

    kno -. "search_docs" .-> qd
    act -. "lookup_order, lookup_customer,<br/>get_invoice" .-> db
    com -. "create_ticket" .-> db

    classDef agent fill:#e8f0fe,stroke:#3b6fd8,color:#1a2b4c
    classDef guard fill:#fff4e0,stroke:#d98a00,color:#4a3000
    classDef person fill:#e6f6ea,stroke:#2e9d4f,color:#123d1f
    classDef store fill:#f3f3f3,stroke:#777,color:#222
    class sup,ext,kno,act agent
    class rev guard
    class hum,com person
    class db,qd store
    style mcp fill:#fafafa,stroke:#999,color:#333
```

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
