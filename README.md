# Multi-Agent Customer Service Desk

A bilingual (German/English) multi-agent system that handles customer emails for a
fictional German electronics shop, **VoltMarkt GmbH**, and measures whether splitting
the work across agents beats a single agent.

> Work in progress. Results table, architecture diagram and demo GIF come after the final evaluation.

## Status

- [x] Week 1, step 1: mock shop data (`data/shop/`)
- [ ] Synthetic email dataset with gold labels (`data/emails/`)
- [ ] Agents, tools, graph
- [ ] Evaluation: single agent vs multi-agent, split by language
- [ ] Deployment (AWS, Terraform, CI/CD)

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
python data/shop/seed_shop.py
pytest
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
