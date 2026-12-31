# CLI Commands, Dashboard Sync & Plugin Hooks

MindzEval's public package (`mindzeval`, Apache-2.0) contains the complete evaluation and security-auditing engine, optional HTTP dashboard sync helpers, and standard Python `importlib.metadata` plugin hooks.

> **Extensibility:** Optional runtime extensions plug in externally through the `importlib.metadata` entry points documented below without modifying the core package.

---

## Dashboard Sync & Worker Commands

All dashboard commands are opt-in and require two environment variables:

```bash
export MINDZEVAL_API_KEY="mz_live_..."
export MINDZEVAL_INGEST_URL="https://your-dashboard.example.com"
```

When set, `mindzeval run` and `mindzeval security` automatically upload summary rollups and generated reports (`json`, `csv`, `html`) via `mindzeval.cloud.push_eval_run()`. Network errors emit a warning and never override local CI threshold exit codes.

### `mindzeval suite push` / `mindzeval suite pull`

Synchronize YAML test suites with a dashboard workspace:

```bash
mindzeval suite push --suite smoke -c mindzeval.yaml
mindzeval suite push --suite smoke --file cases/smoke.yaml --env staging
mindzeval suite pull --suite smoke -o cases/synced.yaml
```

### `mindzeval eval-worker`

Execute queued evaluation jobs from the dashboard inside your own VPC or CI environment:

```bash
mindzeval eval-worker -c mindzeval.yaml --env staging
mindzeval eval-worker -c mindzeval.yaml --env production --once
```

Key safeguards built into `mindzeval.worker.EvalWorker`:
- **Snapshot integrity:** verifies deterministic SHA-256 `snapshot_hash` before running any query.
- **Concurrency fencing:** uses server-issued `fencing_token` values so stale workers cannot overwrite newer job state.
- **Production isolation:** automatically skips `staging_only` cases when `--env production` is active.
- **Cancellation & locking:** polls for cancel signals and supports POSIX advisory leader locking (`fcntl.flock`) for multi-worker deployments.

### `mindzeval verify-deploy`

Report a release/commit fingerprint to the dashboard and trigger all configured `on_deploy` suites:

```bash
mindzeval verify-deploy --env staging --commit-sha "$(git rev-parse HEAD)" --wait
```

---

## Plugin Entry-Point Contract

External packages can extend `mindzeval` without modifying core source files by declaring standard `[project.entry-points]` entries in their `pyproject.toml`:

| Entry-point group | Name | Purpose | Fallback when not installed |
| :--- | :--- | :--- | :--- |
| `mindzeval.runtime` | `protect_app` | Called by `mindzeval.protect_app(*args, **kwargs)` | Raises `ImportError` with installation guidance |
| `mindzeval.cli` | `guard` | Called by `mindzeval guard -- <command>` | Prints error message to `stderr` and exits `1` |
| `mindzeval.adapters` | `correlated` | Wraps `HttpAdapter` inside `EvalWorker` for `X-Request-ID` SQL correlation | Logs a warning and uses plain `HttpAdapter` |

Example plugin declaration:

```toml
[project.entry-points."mindzeval.runtime"]
protect_app = "my_plugin.auto:protect_app"

[project.entry-points."mindzeval.cli"]
guard = "my_plugin.guard_cli:run_guarded_command"

[project.entry-points."mindzeval.adapters"]
correlated = "my_plugin.correlated:CorrelatingHttpAdapter"
```

---

## SQL Guard Defensive Timeout Support

`mindzeval.sql.guard` includes `is_safe_session_timeout_statement()` and an opt-in `allow_safe_session_timeouts` flag (default `False`) on `check_read_only_statements()` and `check_write_policy_statements()`.

When enabled, it allows **only** a single, bounded, strictly positive literal `SET` timeout parameter on the dialect allowlist (e.g., `statement_timeout`, `lock_timeout`, `idle_in_transaction_session_timeout` on PostgreSQL/Redshift; `max_execution_time` on MySQL/MariaDB). Zero/unbounded values (`= 0`), `RESET`, `GLOBAL`/`SYSTEM` scopes, multi-assignments, `search_path`, and `ROLE` changes remain blocked.

---

## HTTP Request ID Propagation

`HttpAdapter` accepts an opt-in `emit_request_id: bool = False` keyword argument. When enabled, each outgoing request includes an `X-Request-ID` header (reusing an explicit header if provided or generating `mz_eval_<hex>`), and preserves `_request_id` inside `response.trace`.
