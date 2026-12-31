# MindzEval

**MindzEval proves your SQL agent is accurate and safe before it reaches users, and keeps proving it on every change.**

[![PyPI](https://img.shields.io/pypi/v/mindzeval)](https://pypi.org/project/mindzeval/)
[![Python 3.11+](https://img.shields.io/pypi/pyversions/mindzeval)](https://pypi.org/project/mindzeval/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/MindzKonnected/mindzeval/blob/main/LICENSE)

> **Release `0.4.0` · New here?** Start with [getting started](https://github.com/MindzKonnected/mindzeval/blob/main/docs/getting-started.md). **Tell us what you think** in [Discussions](https://github.com/MindzKonnected/mindzeval/discussions), or report an unexpected verdict via [My score looks wrong](https://github.com/MindzKonnected/mindzeval/issues/new/choose).

```bash
pip install mindzeval                 # or: pip install "mindzeval[postgres]"
mindzeval quickstart demo && cd demo
mindzeval run                         # scores an example agent; fails some cases on purpose
mindzeval security --list             # preview auto-generated SQL security attack probes
```

Requires Python 3.11 or newer.

## What it does

- **Grades the data, not the SQL.** The agent's results are compared with the results of a reference query, so correct SQL written a different way still passes.
- **Checks the answer key first.** Reference queries are validated against the live database (empty, drift, unstable, NULL groups, orphan-inflated) before any agent is graded.
- **Scores behaviour both ways.** Asking for clarification or declining is rewarded when it's right and penalised when it isn't.
- **Separates display limits from logic errors.** The agent's SQL is re-run without its display `LIMIT`, so a UI row cap isn't mistaken for a wrong query.
- **Checks security & data safety.** Audits SQL injection, write attempts, forbidden tables, system catalog snooping, cross-tenant data leaks (BOLA across raw SQL and structured ORM/MCP tool arguments), PII column/answer leaks, disguised partial/inference attacks, resource-abuse/DoS queries, and DB error leaks — plus schema-aware `mindzeval security` red-teaming (including `--multi-turn`, `--adaptive`, and baseline regression checks).
- **Evaluates writable CRUD, MCP, semantic layers & SQL+Python hybrids.** Supports per-case isolated DB sandboxes and `compare: state` diffing with scoped `write_policy` + HITL confirmation, native `type: mcp` server/agent evaluation, `compare: output` for SQL+Python agents, per-case `actor` RBAC identity, and 13 SQL engines (**PostgreSQL, SQLite, MySQL, MariaDB, Snowflake, BigQuery, DuckDB, SQL Server, Oracle, ClickHouse, Trino, Databricks, Redshift**).
- **Compares models, prompts & history.** Matrix runs evaluate combinations side by side, track tool-call trajectories, and chart quality & security trends across runs.
- **Optional AI-as-a-Judge rubrics.** Grade prose faithfulness, disguised safety violations (`sql_safety_auditor`), custom qualitative rules, and SQL failure causes alongside deterministic execution checks.
- **Readable reports at 1,000+ query scale.** Self-contained HTML reports with plain-English findings, deduplicated security rows, live filtering, `Failures First` triage sorting, and CSV/JSON exports.
- **Read-only by design.** Every query MindzEval runs is parsed and refused unless it is a single read, then executed in a read-only transaction with a timeout and bounded row fetch.

## Your own agent

`mindzeval.yaml`:

```yaml
project: shop-agent
agent:
  type: python
  target: my_project.eval_adapter:answer     # or type: http with a URL
database:
  url: postgresql://reader:${DB_PASSWORD}@db.internal/shop
datasets: cases/*.yaml
```

`cases/customers.yaml`:

```yaml
- id: customers_in_germany
  question: Which customers are in Germany?
  reference_sql: SELECT id FROM customers WHERE country = 'DE'
  key: id

- id: vague_request
  question: Show me the data
  expect: {behavior: clarify}
```

```bash
mindzeval lint       # check config and cases (no connections, no secrets)
mindzeval validate   # check reference queries against the database
mindzeval run        # evaluate; exits 1 if thresholds aren't met
mindzeval security   # audit SQL/PII/BOLA/injection security probes; fails CI on breaches
```

## Framework Integrations

Connect your existing SQL agent with zero mandatory framework dependencies — either via MindzEval's built-in duck-typed helpers (`mindzeval.integrations`) or the generic `type: python` / `type: http` adapters:

- **[LangChain](https://github.com/MindzKonnected/mindzeval/blob/main/docs/integrations/langchain.md):** Wrap `create_sql_agent` / `AgentExecutor` with `langchain_sql_adapter` to extract answers and executed SQL from `intermediate_steps`.
- **[LangGraph](https://github.com/MindzKonnected/mindzeval/blob/main/docs/integrations/langgraph.md):** Connect compiled `StateGraph` agents (both stateful `thread_id` checkpointers and stateless `history`) with `langgraph_adapter`.
- **[LlamaIndex](https://github.com/MindzKonnected/mindzeval/blob/main/docs/integrations/llamaindex.md):** Evaluate `NLSQLTableQueryEngine` (`response.metadata["sql_query"]`) and LlamaIndex `Workflow` SQL agents via `llamaindex_adapter`.
- **[CrewAI](https://github.com/MindzKonnected/mindzeval/blob/main/docs/integrations/crewai.md):** Wrap crews or crew factories with `crewai_adapter`, extracting `json_dict`, `pydantic`, or `raw` outputs cleanly.
- **[Custom Python agents](https://github.com/MindzKonnected/mindzeval/blob/main/docs/integrations/custom-agents.md):** Keep full flexibility with any sync/async Python function (`type: python`), plus built-in helpers for OpenAI Agents SDK (`openai_agents_adapter`), PydanticAI (`pydantic_ai_adapter`), Google ADK (`google_adk_adapter`), Snowflake Cortex Analyst (`cortex_analyst_adapter`), Databricks Genie (`databricks_genie_adapter`), Cube (`cube_adapter`), and dbt Semantic Layer (`dbt_semantic_adapter`).
- **[MCP & HTTP-based agents](https://github.com/MindzKonnected/mindzeval/blob/main/docs/integrations/custom-agents.md#http-based-agents):** Evaluate Model Context Protocol agents/servers (`type: mcp`) as well as TypeScript, Go, Java, or microservice SQL agents directly over REST (`type: http`).

## Dashboard Sync & Runtime Plugin Hooks

MindzEval's core evaluation engine remains completely standalone and open source (Apache-2.0). When connecting to a MindzEval dashboard:

```bash
# Optional: sync suites, run queued evaluation jobs, or trigger on-deploy suites
export MINDZEVAL_API_KEY="mz_live_..."
export MINDZEVAL_INGEST_URL="https://mindzeval.example.com"

mindzeval suite push --suite smoke -c mindzeval.yaml
mindzeval suite pull --suite smoke -o cases/synced.yaml
mindzeval eval-worker -c mindzeval.yaml --env staging
mindzeval verify-deploy --env staging --wait
```

External runtime plugins can integrate via Python `importlib.metadata` entry points:

- `mindzeval.runtime` (`protect_app`) → `mindzeval.protect_app(...)`
- `mindzeval.cli` (`guard`) → `mindzeval guard -- <command>`
- `mindzeval.adapters` (`correlated`) → correlated HTTP replay inside `mindzeval eval-worker`

See [CLI & plugin hooks](https://github.com/MindzKonnected/mindzeval/blob/main/docs/reference/cli-and-plugins.md) for full details.

## Documentation

- [Getting started](https://github.com/MindzKonnected/mindzeval/blob/main/docs/getting-started.md): install, try the example, connect your agent
- [Integration examples](https://github.com/MindzKonnected/mindzeval-integration-examples): runnable SQL agent examples (LangChain, LangGraph, LlamaIndex, CrewAI)
- [Connecting your agent](https://github.com/MindzKonnected/mindzeval/blob/main/docs/guides/connecting-agents.md): Python, LangGraph, LangChain, CrewAI, LlamaIndex, HTTP, saved outputs, model comparison
- [AI as a Judge](https://github.com/MindzKonnected/mindzeval/blob/main/docs/guides/ai-judge.md): faithfulness, custom rubrics, providers, privacy redaction, and budgets
- [Case format](https://github.com/MindzKonnected/mindzeval/blob/main/docs/reference/case-format.md)
- [Config file](https://github.com/MindzKonnected/mindzeval/blob/main/docs/reference/config.md)
- [Agent result record](https://github.com/MindzKonnected/mindzeval/blob/main/docs/reference/agent-response.md)
- [Reading results](https://github.com/MindzKonnected/mindzeval/blob/main/docs/reference/results.md): verdicts, numbers, failure causes, exit codes
- [Custom scorers](https://github.com/MindzKonnected/mindzeval/blob/main/docs/guides/custom-scorers.md)

## Development

```bash
git clone https://github.com/MindzKonnected/mindzeval.git && cd mindzeval
python -m venv .venv && .venv\Scripts\activate      # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev,postgres]"
pytest              # set MINDZEVAL_TEST_POSTGRES_URL to include Postgres
ruff check src tests && ruff format --check src tests && mypy
```

Work happens on `development` through pull requests. `main` is the default branch and `production` holds released versions.

## License

MindzEval is licensed under the [Apache License 2.0](https://github.com/MindzKonnected/mindzeval/blob/main/LICENSE).
