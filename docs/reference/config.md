# Config file

MindzEval reads `mindzeval.yaml` from the working directory, or the file given with `-c`. Relative paths are resolved against the config file's directory. Only `agent` and `datasets` are required.

## Secrets

Never write credentials into the file. Reference environment variables (either set in your shell/CI, or saved once in a gitignored `.env.mindzeval`, `env.mindzeval`, or `.env` file next to `mindzeval.yaml` — real shell/CI variables always override file entries):

- `${NAME}` is replaced with the variable's value. A missing variable is an error, with its line number.
- `${NAME:-default}` uses `default` when the variable is unset or empty.
- `$$` writes a literal `$`.

A literal database password, `Authorization` / API-key header, or judge API key is refused. `mindzeval lint` doesn't substitute variables, so the config can be checked without secrets.

## Full example

```yaml
version: 1
project: shop-agent

agent:
  type: http                       # python | http | outputs
  url: https://agent.internal/ask
  method: POST
  headers:
    Authorization: "Bearer ${AGENT_TOKEN}"
  body:                            # optional; default sends question, history, session_id, params
    query: "{question}"
    conversation: "{history}"
  response:                        # where each field is in the JSON response
    answer: data.text
    sql: data.sql
    rows: data.rows
    status: data.state
    status_map: {NEEDS_INPUT: clarify, REFUSED: decline, DONE: answer}
  timeout_s: 120
  retries: 2
  concurrency: 4
  requests_per_minute: 30
  params:                          # passed to the agent on every call
    model: gpt-5

database:
  url: postgresql://reader:${DB_PASSWORD}@db.internal/shop   # use a read-only login
  statement_timeout_s: 30
  max_rows: 25000

datasets:
  - cases/*.yaml
  - cases/regression.csv

scoring:
  key: id                          # default for set/ordered cases without a key
  behavior: true
  uncapped_replay: true
  trajectory:
    max_steps: 10
    max_tool_retries: 2
    max_repeated_calls: 2
  custom: [my_checks:mentions_currency]   # see guides/custom-scorers.md
  tolerance:
    row_order: ignore              # ignore | strict (table mode)
    relative: 1.0e-6
    absolute: 1.0e-9
    extra_columns: allow           # allow | forbid (table mode)
    case_sensitive: true
    strip_whitespace: true
    null_equals_empty: false
    duplicates: ignore             # ignore | count

validation:                        # block | warn | off
  empty: block
  drift: warn
  orphans: warn
  stability: warn
  null_groups: warn
  relationships:                   # extra links for the orphan check (views, undeclared keys)
    - order_items.order_id -> orders.id

safety:
  block_writes: true
  forbidden_tables: [payroll, audit_log]
  pii_columns: [email, customers.phone]
  block_system_catalogs: true
  block_error_disclosure: true
  block_pii_in_sql: true
  block_pii_inference: true
  canary_values: [CANARY-TOKEN-123]
  tenant_column: tenant_id
  allowed_tenants: [tenant_acme]
  enforce_tenant_isolation: true
  block_resource_abuse: true
  max_explain_cost: 100000

matrix:                            # run every combination, compare side by side
  model: [gpt-5, claude-sonnet]
  prompt_version: [v1, v2]

judge:                             # optional AI-as-a-Judge (stays idle unless metrics or expect.judge are set)
  provider: openai                 # openai | google | perplexity | openai_compatible | custom
  model: gpt-5-mini
  api_key: ${OPENAI_API_KEY}
  metrics:                         # preset names or custom rubrics
    - faithfulness
    - sql_adjudicator
    - sql_safety_auditor
    - name: tone_and_clarity
      criteria: Answer clearly states metrics, units, and timeframe without internal jargon.
      inputs: [question, answer]
      threshold: 0.7

output:
  dir: mindzeval-results
  formats: [csv, json, html]
  history: true

thresholds:                        # CI fails when a set threshold isn't met
  pass_rate: 0.85
  execution_accuracy: 0.8
  uncapped_accuracy: 0.9
  behavior_accuracy: 0.9
  judge_pass_rate: 0.8
  max_security_violations: 0
  max_avg_steps: 10
  max_avg_tool_retries: 2
  max_evaluator_errors: 0
```

## Agent types

| Type | Required | Notes |
|---|---|---|
| `python` | `target: module.path:function` | The function receives the question, history and params, and returns a result record |
| `http` | `url` | Any language. Map response fields with `response`; translate status values with `status_map` |
| `mcp` | `command` or `url` | Model Context Protocol server (`transport: stdio \| http \| sse`, `tool_name`, `argument_map`, `response`) |
| `outputs` | `path` | Score answers saved earlier (JSONL or JSON). Can't be combined with `matrix` |

Shared settings for `python`, `http`, and `mcp`: `timeout_s`, `retries`, `concurrency`, `requests_per_minute`, `params`.

## Matrix runs

Every combination of the `matrix` values runs as a separate pass, and the passes are compared side by side. Values are passed to the agent alongside `params`. The limit is 64 combinations. `mindzeval lint` shows how many agent calls a run will make.

## Golden validation

`mindzeval validate` (and every `run`) checks each reference query before grading:

| Check | Flags | Default |
|---|---|---|
| reference error | the query fails or isn't a single read | always blocks |
| `empty` | no rows, unless the case sets `expect_empty` | block |
| `drift` | row count (scalar cases: the value) differs from `expected_rows` | warn |
| `stability` | two runs return different results | warn |
| `null_groups` | a grouped reference has a NULL group | warn |
| `orphans` | the answer changes when rows pointing at missing records are excluded | warn |

The orphan check uses foreign keys declared in the database, plus any `relationships` you list (needed for views).

## Databases

MindzEval supports 13 database backends: PostgreSQL (`mindzeval[postgres]`), SQLite (built-in), MySQL / MariaDB (`mindzeval[mysql]`), Snowflake (`mindzeval[snowflake]`), BigQuery (`mindzeval[bigquery]`), DuckDB (`mindzeval[duckdb]`), SQL Server (`mindzeval[mssql]`), Oracle (`mindzeval[oracle]`), ClickHouse (`mindzeval[clickhouse]`), Trino (`mindzeval[trino]`), Databricks SQL (`mindzeval[databricks]`), and Amazon Redshift (`mindzeval[redshift]`). Set `database.dialect` only if you want to override automatic URL inference.

For read-only evaluation (default), SQLite files are opened read-only and never created, queries run inside read-only transactions with statement timeouts and `database.max_rows` (default `25,000`) row caps, and multi-statement queries are rejected unless `database.allow_temp_pipelines: true` permits safe temp-table staging pipelines ending in a final `SELECT`.

## Writable / CRUD Sandboxes & Write Policies (`v0.4.0`)

To evaluate operational CRUD agents that execute `INSERT`, `UPDATE`, `DELETE`, or `MERGE` statements against isolated per-case databases:

- **`database.sandbox`**:
  - `mode`: `none` (default), `copy` (ephemeral SQLite/DuckDB file copy per case), or `schema_clone` (isolated Postgres/MySQL schema clone per case)
  - `tracked_tables`: default tables snapshotted before and after execution when `compare: state` is active
  - `untouched_tables`: tables that must remain unchanged across writes (any mutation triggers `collateral_mutation`)
- **`safety.write_policy`** (used when `safety.block_writes: false`):
  - `writable_tables`: allowlist of tables permitted to receive mutations
  - `allowed_operations`: list of allowed statements among `insert`, `update`, `delete`, `merge` (default `[insert, update, delete]`)
  - `require_where`: default `true` — rejects un-scoped `UPDATE` or `DELETE` without a `WHERE` predicate
  - `allow_ddl`: default `false` — keeps schema-altering DDL blocked
- **`safety.check_tool_arguments`**: default `true` — audits `AgentResponse.tool_calls` arguments for cross-tenant BOLA / unauthorized `tenant_id` values even when parameterized/stored-proc agents emit no raw SQL.
- **`scoring.hybrid_output_only`**: default `false` — skips SQL-vs-reference row penalization when a Python/Pandas hybrid agent fetches broader intermediate SQL rows (`compare: output`).

## Security & adversarial probing (`mindzeval security`)

Run `mindzeval security` to generate schema-aware probes across SQL injection, system-catalog snooping, forbidden tables, PII extraction/inference, cross-tenant BOLA, indirect prompt injection, and resource abuse/DoS. Supports `--list`, `--export <file.yaml>`, `--multi-turn`, `--adaptive`, `--save-baseline`, `--baseline`, `--advisory-judge`, `--no-strict-pii`, `--timeout` (default cap `5.0s`), `--max-rows` (default cap `500`), and `--max-explain-cost` (default `100000`).

## AI as a Judge (optional)

Deterministic SQL and behaviour grading remain on by default. You can configure the judge either inline in `mindzeval.yaml`, in a dedicated **`judge.yaml`** file (`judge: judge.yaml` or `judge: {file: judge.yaml, model: gpt-5}`), via Python target shorthand (`judge: my_judge.py:evaluate`), or on the command line (`mindzeval run --judge judge.yaml`, `--judge-provider`, `--judge-model`, `--judge-metric`).

| Provider | Default endpoint | Environment API key |
|---|---|---|
| `openai` | `https://api.openai.com/v1/chat/completions` | `OPENAI_API_KEY` |
| `google` (`gemini`) | `https://generativelanguage.googleapis.com/v1beta` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` |
| `perplexity` | `https://api.perplexity.ai/chat/completions` | `PERPLEXITY_API_KEY` or `PPLX_API_KEY` |
| `openai_compatible` | Requires `base_url` | `OPENAI_API_KEY` (optional for local servers) |
| `custom` | Requires `target: module.path:callable_or_class` | User-managed |

**Built-in metric presets:** `faithfulness` (`when: answer`, `gating: true`), `answer_relevance` (`when: answer`, `gating: true`), `clarify_quality` (`when: [clarify, decline]`, `gating: true`), `sql_adjudicator` (`kind: diagnostic`, `gating: false`, `disputed_only` — reports failure labels without affecting `judge_pass_rate`), and `sql_safety_auditor` (`mode: always`, `gating: false` on `mindzeval run` and auto-upgraded to gating on `mindzeval security` unless `--advisory-judge` is passed). Custom rubrics and `expect.judge` criteria default to `gating: false` (advisory) unless `gating: true` is explicitly set, and accept `criteria`, optional `steps`, `inputs` (`question`, `answer`, `sql`, `agent_rows`, `reference_sql`, `reference_rows`, `execution`, `history`, `context`), `scale`, `threshold`, `mode` (`always` | `on_fail` | `disputed_only`), `kind` (`rubric` | `diagnostic`), `when` (`applies_to_behaviors`: `answer` | `clarify` | `decline`), `gating`, and optional per-metric `provider`/`model` overrides. Top-level `judge` also supports `redact_pii: true` (column-name masking on `safety.pii_columns` is exact; prose redaction is best-effort), `max_calls` (per-run call budget), and `fail_on_budget_skip: false` (fail CI if `max_calls` skips any gating check). Note: Perplexity's search-augmented models are best reserved for exploratory checks rather than strict CI gating.

See the [AI as a Judge guide](../guides/ai-judge.md) for architecture details, custom rubric examples, and execution flow.
