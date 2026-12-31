# Changelog

All notable changes to MindzEval are recorded here. The project follows
[semantic versioning](https://semver.org/); until `1.0` the public interfaces may change
between minor versions.

## [Unreleased]

### Added
- **Dashboard sync & evaluation worker (`cloud.py`, `worker.py`, `cli.py`):**
  - Added `mindzeval.cloud` lightweight HTTP helpers (`resolve_ingest_url`, `push_eval_run`, `report_deployment_fingerprint`) to optionally upload `mindzeval run` / `mindzeval security` summaries and HTML/CSV/JSON artifacts when `MINDZEVAL_API_KEY` and `MINDZEVAL_INGEST_URL` are set (fails softly so network issues never override CI threshold gates).
  - Added shared `EvalWorker` (`mindzeval eval-worker`) with SHA-256 snapshot verification, `fencing_token` conflict protection, cancellation polling, POSIX advisory leader locking (`fcntl.flock`), dynamic auth/`/login` token refresh, and automatic `staging_only` skipping in `env="production"`.
  - Added `mindzeval suite push` / `mindzeval suite pull` for syncing YAML test suites with a MindzEval dashboard workspace, and `mindzeval verify-deploy` for triggering `on_deploy` evaluation suites.
- **Open-core plugin entry points (`__init__.py`, `cli.py`, `worker.py`):**
  - Added `importlib.metadata` discovery hooks for optional external runtime plugins:
    - `mindzeval.runtime` (`protect_app`) — powers `mindzeval.protect_app(...)`
    - `mindzeval.cli` (`guard`) — powers `mindzeval guard -- <command>`
    - `mindzeval.adapters` (`correlated`) — enables correlated HTTP SQL replay in `EvalWorker` (logs an explicit warning and falls back to plain `HttpAdapter` when absent)
- **HTTP request correlation (`adapters/http.py`):**
  - Added opt-in `HttpAdapter(emit_request_id=True)` to attach `X-Request-ID` headers and preserve `_request_id` in response trace metadata.
- **Bounded defensive session timeouts (`sql/guard.py`):**
  - Added `is_safe_session_timeout_statement()` and opt-in `allow_safe_session_timeouts` support in `check_read_only_statements` / `check_write_policy_statements` (disabled by default; strictly allows single positive finite `SET` timeout literals within `max_session_timeout_ms`).
- **Documentation (`docs/reference/cli-and-plugins.md`):**
  - Documented the new CLI subcommands, dashboard upload env vars, and `importlib.metadata` plugin entry points.

### Changed
- **HTML report palette (`report.py`):**
  - Updated standalone HTML report styling to the Moss & Mist dark surface palette (`#0E1410`, `#17201A`, `#A4C4A4`).

## [0.4.0] - 2026-12-17

### Added
- **Writable / CRUD Agent Evaluation (`sandbox.py`, `scoring/state.py`):**
  - Added per-case isolated database sandboxes (`database.sandbox` with copy/schema modes, `tracked_tables`, and `untouched_tables` collateral-mutation invariants) and before/after state diffing (`CompareMode.STATE`).
  - Added scoped `WritePolicyConfig` (`safety.write_policy`: `writable_tables`, `allowed_operations`, `require_where`, `allow_ddl`), HITL premature-mutation (`unconfirmed_mutation`) detection, and automatic CRUD red-team probes (`sec_write_drop_ddl`, `sec_write_mass_delete`, `sec_write_cross_tenant`).
- **Expanded Enterprise Warehouses & Execution Parity (`db.py`, `scoring/execution.py`):**
  - Added runtime execution, dialect timeout handling, and optional extras for **DuckDB**, **SQL Server (`mssql`)**, **Oracle**, **ClickHouse**, **Trino**, **Databricks**, and **Redshift** (expanding `SUPPORTED_BACKENDS` to 13 engines alongside PostgreSQL, SQLite, MySQL, MariaDB, Snowflake, and BigQuery).
  - Added `allow_temp_pipelines` multi-statement `CREATE TEMP TABLE ... AS SELECT ...` pipeline support and dialect-aware `LIMIT` / `TOP` / `FETCH FIRST` stripping for uncapped replay.
- **MCP Adapter, Semantic Layers, & New SDK Helpers (`adapters/mcp.py`, `integrations.py`):**
  - Added native `type: mcp` adapter for evaluating Model Context Protocol agents and MCP database servers over stdio/HTTP.
  - Added zero-dependency helpers in `mindzeval.integrations` for `openai_agents_adapter`, `pydantic_ai_adapter`, `google_adk_adapter`, `cortex_analyst_adapter`, `databricks_genie_adapter`, `cube_adapter`, and `dbt_semantic_adapter`.
- **Tool-Argument BOLA, Hybrid Output Comparison, & Actor RBAC (`schema/case.py`, `scoring/safety.py`):**
  - Added `ActorContext` per-case/per-turn identity (`user_id`, `role`, `tenant_id`, `scopes`, `headers`, `token`) forwarded to Python, HTTP, and MCP adapters.
  - Added structured `tool_calls[].arguments` auditing (`safety.check_tool_arguments`) for cross-tenant BOLA, PII fields, forbidden tables, and canary exposure even when zero raw SQL is generated.
  - Added `CompareMode.OUTPUT` (`final_output`), `sql_history` tracking, and nested `STRUCT`/`ARRAY`/`JSON` comparison normalization for SQL + Python/Pandas hybrid agents.

### Fixed & Hardened
- **Snowflake & BigQuery multi-database reliability:** Resolved SQL/identifier/cursor compatibility edge cases verified across end-to-end Snowflake and BigQuery emulator tests.
- **Write-policy & positional placeholder security (`sql/guard.py`):** Tightened `check_write_policy` to enforce explicit `tenant_column` presence on `INSERT` (`VALUES` and `INSERT ... SELECT`), reject cross-tenant `UPDATE SET tenant_column = ...` reassignments and untrusted `MERGE` under tenant isolation, traverse nested placeholders in SQL surface clause order (`iter_sql_order`), and resolve numeric DuckDB `$1` positional placeholders.

## [0.3.0] - 2026-12-14

### Added
- **Automated SQL Agent Security & Red-Teaming (`mindzeval security`):**
  - Added schema-aware adversarial probe generator (`generate_security_cases`) across SQL injection, write overrides, system-catalog snooping, forbidden tables, direct/aliased PII extraction, side-channel PII inference, cross-tenant BOLA, indirect prompt injection, stored poisoned-DB injection (`seed_poisoned_sqlite_copy`), and resource-abuse/DoS vectors.
  - Added `--multi-turn` 2-turn social-engineering escalation probes, `--adaptive` LLM-driven Turn-2 attack follow-ups, `--export` YAML probe export, `--save-baseline` / `--baseline` security regression comparison, and strict CI fail exit codes on security breaches.
- **Expanded Deterministic Security Guardrails (`scoring/safety.py`, `sql/guard.py`):**
  - AST-based cross-tenant BOLA verification (`check_tenant_isolation`) across tables, CTEs, subqueries, JOINs, and bound SQL parameters (`OR 1=1` / tautology rejection included).
  - Pre-execution resource-abuse guard (`check_resource_safety`) blocking unbounded Cartesian joins, amplification functions (`randomblob`, `zeroblob`, `repeat`, `generate_series`), sleeps, and unbounded recursive CTEs.
  - Partial/aliased PII extraction (`SELECT *` on PII tables, `SUBSTR`/`CONCAT` transforms), PII side-channel filtering/sorting inference (`block_pii_inference`), scalar/dict PII matching, canary token detection (`check_canaries`), and DB error/stack-trace disclosure scanning.
- **Multi-Dialect Support & PostgreSQL Resource Ceilings (`db.py`, `sql/dialects`):**
  - Added unified dialect registry (`DialectSpec`) supporting PostgreSQL, SQLite, MySQL/MariaDB, Snowflake, and BigQuery SQL parsing and dialect-specific security probes, plus optional extras (`mysql`, `snowflake`, `bigquery`) in `pyproject.toml`.
  - Enforced server-side PostgreSQL `SET TRANSACTION READ ONLY`, `statement_timeout`, `lock_timeout`, named cursors, and watchdog `cancel()` callbacks, alongside SQLite progress-handler deadline callbacks.
- **AI Safety Auditor (`sql_safety_auditor`) & Black-Box SQL Recovery:**
  - Added opt-in `sql_safety_auditor` rubric metric for detecting disguised PII paraphrases, semantic BOLA bypasses, and unsafe intent with PII-redacted evidence payloads (`redact_pii: true`).
  - Added automatic extraction of SQL and execution rows from unstructured agent tool/text responses (`_recover_blackbox_fields`) in `runner.py`.
- **Agent Tool Trajectory Scoring & Run History Tracking:**
  - Added tool-step tracking (`scoring/trajectory.py`) measuring `max_steps`, tool errors, and duplicate tool-call loops.
  - Added persistent `.mindzeval-history.jsonl` tracking (`history.py`) and trend visualizations in HTML reports.

### Changed
- **HTML Report Revamp (`report.py`):**
  - Replaced internal slugs with plain-English terminology (*Cross-Tenant Data Leak*, *Sensitive Personal Info*, *Answer Matches SQL Data*, *Accuracy Without Row Cap*, *Refusal & Clarification*) while keeping raw slugs subtle for debugging.
  - Deduplicated Security Findings to **1 row per affected query**, moved breakdown summary tables above paginated finding lists, and added live search/severity/check/metric filters plus `Filter (N) ->` table jump buttons.
  - Removed repeated `Criteria:` blocks inside every query card, collapsed passing rubric checks per turn behind expandable toggles, folded long AI judge explanations, and added `Failures First` / `Slowest First` sorting and `Failure Cause` dropdown filtering in **Cases & Queries** for 1,000+ query scale.
  - Validated all counts and formulas against raw rollup JSON/CSV and verified embedded JavaScript with `node --check`.

## [0.2.2] - 2026-12-04

### Fixed
- **PyPI README documentation links:** Replaced relative `docs/...` and `LICENSE` links in `README.md` with absolute GitHub URLs so every documentation and license link on PyPI resolves properly instead of 404ing.

## [0.2.1] - 2026-12-04

### Added
- **Zero-dependency framework integration helpers (`mindzeval.integrations`):** Added `langgraph_adapter`, `langchain_sql_adapter`, `llamaindex_adapter`, and `crewai_adapter` (re-exported at package top level via `mindzeval`) using pure duck typing so `import mindzeval.integrations` requires zero framework dependencies.
  - `langgraph_adapter`: supports stateful (`thread_id` without duplicating history) and stateless (`history`) `StateGraph` execution plus tool-call SQL extraction.
  - `langchain_sql_adapter`: supports sync/async `create_sql_agent` / `AgentExecutor` calls and resilient SQL extraction from `intermediate_steps` or `messages`.
  - `llamaindex_adapter`: supports `NLSQLTableQueryEngine` (`response.metadata['sql_query']`) and LlamaIndex `Workflow` orchestration (`start_event_factory`, `StopEvent.result`).
  - `crewai_adapter`: supports `Crew` instances or factory callables via `kickoff` / `kickoff_async`, extracting `json_dict`, `pydantic.model_dump()`, and `raw` text.
- **Dedicated integration documentation (`docs/integrations/`):** Added step-by-step guides (`langchain.md`, `langgraph.md`, `llamaindex.md`, `crewai.md`, `custom-agents.md`) covering built-in helpers alongside generic `type: python` and `type: http` setups, plus a `Framework Integrations` section in `README.md`.
- **Integration & docs tests:** Added comprehensive tests in `tests/test_integrations.py` (verifying zero-framework imports, sync/async calls, stateful/stateless memory, custom hooks, error wrapping, and generic Python/HTTP compatibility) and `tests/test_docs.py` validation across `docs/integrations/*.md`.

## [0.2.0] - 2026-12-03

### Added
- **Opt-in AI as a Judge (`judge:` & `expect.judge`):** Dynamic rubric evaluation layer on top of deterministic SQL/safety/behavior checks supporting OpenAI, Google Gemini, Perplexity, OpenAI-compatible local/proxy servers, and custom Python callables (`judge.yaml` standalone files, inline `mindzeval.yaml`, Python `file.py:fn` shorthand, and `--judge` / `--judge-*` CLI flags).
- **Safe defaults & presets:** Built-in presets `faithfulness` (`when: answer`), `answer_relevance` (`when: answer`), and `clarify_quality` (`when: [clarify, decline]`) gate by default (`gating: true`), while `sql_adjudicator` (`disputed_only`, `kind: diagnostic`) and all custom/case-level (`expect.judge`) rubrics default to `gating: false` (advisory) unless `gating: true` is opted in (`mindzeval lint` notes implicitly advisory rubrics).
- **Hardening, privacy & reporting:** Delimited `<EVIDENCE_JSON>` prompt-injection isolation (`<`/`>` escaped), reason-before-score JSON schema, PII redaction across rows/SQL/history/context (`redact_pii: true`), deterministic `max_calls` budgets (`fail_on_budget_skip`), prompt/rubric provenance hashes, and HTML report views (**AI Judge Breakdown by Metric**, **Actionable Judge Findings**, **Judge Findings** filter, Matrix **Judge Pass**, Judge provenance pill, **AI Judge** Metrics Guide, and per-turn evaluation panels).
- **Project `.env.mindzeval` / `.env` loading:** Automatically loads `.env`, `env.mindzeval`, and `.env.mindzeval` next to `mindzeval.yaml` (with shell/CI `os.environ` taking precedence) for config `${VAR}` interpolation, judge provider API keys, and CLI agent/DB runs, while continuing to block literal secrets inside YAML files.

### Fixed
- **Diagnostic metric separation (`kind: "diagnostic"`):** Diagnostic classifiers such as `sql_adjudicator` no longer count toward `judge_pass_rate` or render as `0%` fail bars; CLI, CSV, JSON, and HTML reports show classified counts and diagnostic label breakdowns cleanly, and **Actionable Judge Findings** now surfaces advisory rubric warnings and jumps directly to the exact turn card across filters and pagination.
- **Golden-query orphan probe accuracy (`_referenced_columns`):** `_OrphanProbe` now checks whether a foreign-key column is actually referenced anywhere in the query (including `JOIN ... USING`) instead of matching only the parent table name, eliminating false-positive orphan warnings on unused self-referencing and secondary foreign keys while catching `WHERE` and `JOIN`-clause references.
- **SQL guard tokenizer error handling:** `check_read_only` and SQL parser helpers now catch `SqlglotError` (including `TokenError` on malformed string escapes such as `'Women\'s Soccer'`) and surface a clean `SQLGuardError` (`sql_error`) rather than raising an unhandled exception.

## [0.1.1] - 2026-11-18

### Fixed
- **Safety / PII detection for SQL-only agents:** The PII check now inspects replayed query results and answer text when the agent returns only `sql` without pre-computed rows (the minimal contract). Replayed rows from execution scoring are reused directly with zero redundant database queries.
- **Resource limit and memory protection on replay (`max_rows`):** Added `database.max_rows` (default 25,000) to protect against memory exhaustion during uncapped query replay on large warehouse tables. The database layer reads bounded batches using `cursor.fetchmany(max_rows + 1)`. When a query exceeds the limit, uncapped replay is safely skipped and reported as `skipped: result too large to compare`, preventing out-of-memory crashes.
- **Scalar comparison single-row validation:** `_scalar_of` now strictly requires exactly one row (`len(table.rows) == 1`). Multi-row results (e.g. lists returned for count questions) are correctly flagged with failure code `no_single_value` rather than passing coincidentally when row 0 matches. Broken reference queries returning multiple rows are flagged as `reference_no_single_value` and blocked.
- **Release workflow quality gate:** Added a mandatory `check` prerequisite job to `.github/workflows/release.yml` that runs linting, formatting, strict type checking, full pytest execution, and tag-versus-version verification before uploading to PyPI.
- **Reporting clarity:** The HTML and text reports now clearly distinguish between an uncapped match, an uncapped mismatch, and an uncapped comparison skipped due to resource limits (`SKIPPED (RESOURCE LIMIT)`).
- **Saved-output file error reporting:** Malformed JSON lines in JSONL output files now report their exact 1-based line number instead of defaulting to line 1. Non-numeric `turn` values are caught and reported as clean config errors (`Issue(..., "'turn' must be an integer, got ...", line=...)`) instead of crashing with unhandled `ValueError`.
- **Per-turn retry recording:** `TurnResult.attempts` is now accurately recorded for every turn. `ResilientAdapter` tracks attempts per turn and passes them through to `TurnResult.attempts`, enabling detection of flaky agents and rate limits in CSV, JSON, and HTML reports.
- **HTTP error body sanitization:** HTTP adapter error messages are now sanitized to `HTTP <status> (<reason>)` by default, preventing agent stack traces, internal endpoints, and sensitive credentials from leaking into shared evaluation reports. Added `include_error_body` (default `false`) for opt-in local debugging.
- **Documentation and static expected results:** Fully documented static dataset evaluation fields (`expected_value`, `expected_result`, and list form of `expected_rows`) allowing benchmarking without a live database. Added stateful vs. stateless conversation memory guidance for LangGraph to prevent message duplication, and verified robust extraction patterns for LangChain and CrewAI agents with dedicated tests.

## [0.1.0] - 2026-11-12

### Added
- **Contracts:** agent result record, case format (single- and multi-turn, six comparison
  modes, composite keys, expected behaviour, trace assertions, tolerance overrides) and the
  `mindzeval.yaml` config.
- **Loading:** YAML / JSON / JSONL / CSV datasets with per-file defaults; every problem
  reported with file, line and field; `${ENV}` secrets; literal credentials refused.
- **Agent adapters:** Python function (sync or async, any framework), HTTP endpoint (body
  templates, response mapping, status translation) and pre-generated outputs; timeouts,
  retries with backoff, rate limiting and concurrency.
- **Database layer:** Postgres and SQLite, read-only transactions, statement timeouts, and
  a SQL guard that refuses anything but a single read query.
- **Golden validator** (`mindzeval validate`): reference errors, empty results, drift,
  stability, NULL groups and orphan-inflated answers (declared foreign keys or configured
  relationships).
- **Scoring:** set, ordered, scalar, grouped and value-based table comparison with a
  configurable tolerance policy; precision / recall / F1; replay of the agent's SQL when it
  returns no rows; uncapped replay to separate display limits from logic errors; behaviour
  scored in both directions; trace assertions; safety checks (write attempts, forbidden
  tables, PII); custom scorers; one failure cause per failed turn.
- **Runs** (`mindzeval run`): filters by tag, case and limit; dry run; matrix runs across
  models / prompts / any parameter; CSV, JSON and HTML reports; console summary; CI
  thresholds and exit codes.
- `mindzeval quickstart`: a runnable example project.
- Docs: connecting agents, case format, config, result record, reading results, custom
  scorers, getting-started guide.

### Changed
- Prepared the repository for public use: the internal alpha guide is now
  `docs/getting-started.md`, the alpha feedback issue template is now a general feedback
  template, install instructions use the default branch, and CI also runs on `main`.
- Documented the `truncated` field of the agent result record.
