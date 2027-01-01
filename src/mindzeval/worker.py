"""Shared evaluation worker engine for CLI runners and optional runtime plugins.

Reuses MindzEval's single evaluation stack (``runner.py``, ``scoring/*``,
``adapters/*``, ``report.py``) so standalone ``mindzeval eval-worker`` and
plugin-hosted embedded runners stay 100% consistent.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import re
import socket
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import httpx
import yaml
from pydantic import SecretStr

from mindzeval._version import __version__
from mindzeval.loading import Project, load_cases, load_env_files, load_project
from mindzeval.report import build_rollup, check_thresholds, write_reports
from mindzeval.results import TurnResult
from mindzeval.runner import run_project
from mindzeval.schema.config import (
    Config,
    DatabaseConfig,
    HttpAgentConfig,
    OutputConfig,
    PythonAgentConfig,
    ResponseMapping,
)
from mindzeval.sql.guard import dialect_from_url

if TYPE_CHECKING:
    from mindzeval.adapters.base import Adapter

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

logger = logging.getLogger("mindzeval.worker")

EvalEnv = Literal["staging", "production"]
AuthHeadersProvider = Callable[[], Mapping[str, str]]


def resolve_eval_base_url(raw_url: str) -> str:
    """Normalize a dashboard or ingest URL down to the control-plane origin."""
    base = (raw_url or "").strip().rstrip("/")
    for suffix in ("/api/v1/ingest/traces", "/api/v1/ingest/runs", "/api/v1/ingest"):
        if base.endswith(suffix):
            return base[: -len(suffix)]
    return base


def canonical_snapshot_hash(
    cases: Sequence[Mapping[str, Any]], thresholds: Mapping[str, Any]
) -> str:
    """Compute the deterministic sorted-key SHA-256 snapshot digest matching the dashboard."""
    canonical = json.dumps(
        {
            "thresholds": dict(thresholds),
            "cases": [
                {
                    "case_key": c.get("case_key"),
                    "question": c.get("question"),
                    "turns": c.get("turns"),
                    "expected_behavior": c.get("expected_behavior"),
                    "compare_mode": c.get("compare_mode"),
                    "reference_sql": c.get("reference_sql"),
                    "expected_rows": c.get("expected_rows"),
                    "actor": c.get("actor"),
                    "safety_scope": c.get("safety_scope"),
                }
                for c in cases
                if c.get("enabled", True) and not c.get("archived", False)
            ],
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_yaml_cases_from_snapshot(
    raw_cases: Sequence[Mapping[str, Any]],
    *,
    default_keys: Sequence[str],
    env: EvalEnv,
) -> list[dict[str, object]]:
    """Convert snapshot rows into ``load_cases``-compatible YAML entries.

    Enforces production isolation independently of dashboard UI settings by
    dropping ``staging_only`` cases when ``env == "production"``.
    """
    filtered = [
        c for c in raw_cases if env != "production" or c.get("safety_scope") != "staging_only"
    ]
    yaml_cases: list[dict[str, object]] = []
    for c in filtered:
        behavior = str(c.get("expected_behavior") or "answer").strip().lower()
        ref_sql = str(c["reference_sql"]).strip() if c.get("reference_sql") else ""
        compare_mode = str(c.get("compare_mode") or "").strip().lower()
        has_expected_rows = bool(c.get("expected_rows"))
        if not ref_sql and not has_expected_rows:
            compare_mode = "none"
        elif not compare_mode:
            compare_mode = "set" if default_keys else "table"

        entry: dict[str, object] = {
            "id": str(c.get("case_key") or c.get("id") or "case"),
            "category": str(c.get("category") or "general"),
            "question": str(c.get("question") or ""),
            "expect": {"behavior": behavior},
            "tags": list(c.get("tags") or []),
        }
        if ref_sql:
            entry["reference_sql"] = ref_sql
        if compare_mode:
            entry["compare"] = compare_mode
        case_key_col = c.get("key")
        if compare_mode in ("set", "ordered"):
            if case_key_col:
                entry["key"] = case_key_col
            elif default_keys:
                entry["key"] = list(default_keys)
        yaml_cases.append(entry)
    return yaml_cases


def _read_dotted(payload: Any, path: str) -> Any:
    cur = payload
    for part in path.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        elif isinstance(cur, Sequence) and not isinstance(cur, (str, bytes)):
            try:
                cur = cur[int(part)]
            except (ValueError, IndexError):
                return None
        else:
            return None
    return cur


def _fetch_login_token(
    *,
    login_url: str,
    login_body: Mapping[str, Any],
    token_path: str = "access_token",
    timeout_s: float = 10.0,
) -> str | None:
    """Perform an opt-in login POST before an eval run without logging credentials or tokens."""
    with httpx.Client(timeout=timeout_s) as client:
        resp = client.post(login_url, json=dict(login_body))
        resp.raise_for_status()
        data = resp.json()
    for candidate in (token_path, "token", "access_token", "data.access_token", "data.token"):
        val = _read_dotted(data, candidate)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def resolve_eval_auth_headers(
    *,
    static_headers: Mapping[str, str] | None = None,
    auth_callback: AuthHeadersProvider | None = None,
    login_url: str | None = None,
    login_body: Mapping[str, Any] | None = None,
    login_token_path: str = "access_token",
) -> dict[str, str]:
    """Assemble outbound auth headers dynamically right before each evaluation job."""
    headers: dict[str, str] = {str(k): str(v) for k, v in (static_headers or {}).items()}
    env_tok = (os.environ.get("MINDZEVAL_EVAL_AUTH_TOKEN") or "").strip()
    if env_tok and "Authorization" not in headers and "authorization" not in headers:
        headers["Authorization"] = f"Bearer {env_tok}"
    if callable(auth_callback):
        dyn = auth_callback()
        if isinstance(dyn, Mapping):
            for k, v in dyn.items():
                headers[str(k)] = str(v)
        return headers
    if login_url and login_body and not any(k.lower() == "authorization" for k in headers):
        tok = _fetch_login_token(
            login_url=login_url,
            login_body=login_body,
            token_path=login_token_path,
        )
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
    return headers


def extract_engine_url(engine: Any) -> str | None:
    """Best-effort extraction of the concrete SQLAlchemy URL (including password)."""
    if engine is None:
        return None
    url = getattr(engine, "url", None)
    if url is None:
        return None
    render = getattr(url, "render_as_string", None)
    if callable(render):
        return str(render(hide_password=False))
    return str(url)


def build_project_from_runtime(
    *,
    project_name: str,
    db_url: str | None,
    eval_url: str | None,
    eval_target: Callable[..., Any] | None,
    response_map: Mapping[str, Any] | None = None,
    auth_headers: Mapping[str, str] | None = None,
    formats: Sequence[Literal["csv", "json", "html"]] = ("csv", "json", "html"),
    dialect: str | None = None,
) -> Project:
    """Build a valid in-memory ``Project`` without requiring a separate ``mindzeval.yaml``."""
    agent_cfg: HttpAgentConfig | PythonAgentConfig
    if eval_url:
        rm_kwargs: dict[str, Any] = dict(response_map or {})
        agent_cfg = HttpAgentConfig(
            type="http",
            url=eval_url,
            headers=dict(auth_headers or {}),
            response=ResponseMapping(**rm_kwargs),
        )
    elif eval_target is not None:
        raw_mod = str(getattr(eval_target, "__module__", "mindzeval") or "mindzeval")
        safe_mod = ".".join(re.sub(r"\W+", "_", p).strip("_") or "app" for p in raw_mod.split("."))
        raw_qual = str(
            getattr(eval_target, "__qualname__", getattr(eval_target, "__name__", "agent"))
        )
        raw_attr = raw_qual.split(".")[-1]
        safe_attr = re.sub(r"\W+", "_", raw_attr).strip("_") or "inline_agent"
        if safe_attr[0].isdigit():
            safe_attr = f"_{safe_attr}"
        if safe_mod[0].isdigit():
            safe_mod = f"_{safe_mod}"
        target_str = f"{safe_mod}:{safe_attr}"
        agent_cfg = PythonAgentConfig(type="python", target=target_str)
    else:
        raise ValueError(
            "Embedded eval worker requires either eval_url (MINDZEVAL_EVAL_URL), "
            "eval_target (Python callable), or config_path (mindzeval.yaml)."
        )

    db_cfg = (
        DatabaseConfig(
            url=SecretStr(db_url),
            dialect=dialect or dialect_from_url(db_url),
        )
        if db_url
        else None
    )
    cfg = Config(
        project=project_name,
        agent=agent_cfg,
        database=db_cfg,
        datasets=["inline_snapshot.yaml"],
        output=OutputConfig(formats=list(formats)),
    )
    return Project(config=cfg, cases=[])


@contextlib.contextmanager
def _scoped_env(directory: Path) -> Any:
    added: list[str] = []
    for key, value in load_env_files(directory).items():
        if key not in os.environ:
            os.environ[key] = value
            added.append(key)
    try:
        yield
    finally:
        for key in added:
            os.environ.pop(key, None)


class _ProcessLeaderLock:
    """Best-effort advisory POSIX lock so multi-worker servers spawn only 1 poller per container."""

    def __init__(self, key: str, *, enabled: bool = True) -> None:
        self._enabled = enabled and fcntl is not None
        self._fd: int | None = None
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        self._path = Path(tempfile.gettempdir()) / f"mindzeval_worker_{digest}.lock"

    def try_acquire(self) -> bool:
        if not self._enabled:
            return True
        if self._fd is not None:
            return True
        try:
            fd = os.open(str(self._path), os.O_CREAT | os.O_RDWR, 0o600)
            assert fcntl is not None
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._fd = fd
            return True
        except OSError:
            return False

    def release(self) -> None:
        if self._fd is None:
            return
        with contextlib.suppress(OSError):
            if fcntl is not None:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
        with contextlib.suppress(OSError):
            os.close(self._fd)
        self._fd = None


@dataclass
class EvalWorkerConfig:
    """Configuration shared between CLI ``eval-worker`` and embedded plugin runners."""

    api_key: str
    dashboard_url: str
    env: EvalEnv = "staging"
    runner_id: str | None = None
    runner_name: str | None = None
    poll_interval_s: float = 10.0
    heartbeat_interval_s: float = 20.0
    config_path: str | Path | None = None
    eval_url: str | None = None
    eval_target: Callable[..., Any] | None = None
    eval_db_url: str | None = None
    eval_dialect: str | None = None
    project_name: str = "sql-agent"
    response_map: Mapping[str, Any] | None = None
    auth_headers: Mapping[str, str] | None = None
    auth_callback: AuthHeadersProvider | None = None
    login_url: str | None = None
    login_body: Mapping[str, Any] | None = None
    login_token_path: str = "access_token"
    use_leader_lock: bool = False
    print_fn: Callable[[str], None] = field(default=lambda msg: print(msg, flush=True))


class EvalWorker:
    """Reusable evaluation worker that polls the dashboard and executes jobs via ``run_project``."""

    def __init__(self, config: EvalWorkerConfig) -> None:
        self.config = config
        self.base_url = resolve_eval_base_url(config.dashboard_url)
        if not config.api_key or not self.base_url:
            raise ValueError("EvalWorker requires non-empty api_key and dashboard_url.")
        host = socket.gethostname()
        self.runner_id = (
            config.runner_id
            or os.environ.get("MINDZEVAL_RUNNER_ID")
            or f"runner_{host}_{config.env}_{os.getpid()}"
        )
        self.runner_name = config.runner_name or f"{host} ({config.env})"
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_heartbeat_at = 0.0
        self._leader_lock = _ProcessLeaderLock(
            f"{self.base_url}:{config.api_key}:{config.env}",
            enabled=config.use_leader_lock,
        )
        self._project_cache: Project | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _emit(self, message: str) -> None:
        with contextlib.suppress(Exception):
            self.config.print_fn(message)

    def _load_project_base(self) -> Project:
        if self.config.config_path:
            if self._project_cache is None:
                self._project_cache = load_project(self.config.config_path)
            return self._project_cache
        return build_project_from_runtime(
            project_name=self.config.project_name,
            db_url=self.config.eval_db_url,
            eval_url=self.config.eval_url,
            eval_target=self.config.eval_target,
            response_map=self.config.response_map,
            auth_headers=self.config.auth_headers,
            dialect=self.config.eval_dialect,
        )

    def _dialect_label(self, project: Project) -> str:
        if project.config.database and project.config.database.url:
            return dialect_from_url(project.config.database.url.get_secret_value()) or ""
        return self.config.eval_dialect or ""

    def _heartbeat(
        self,
        client: httpx.Client,
        dialect: str,
        current_job_id: str | None = None,
        *,
        force: bool = False,
    ) -> None:
        now_m = time.monotonic()
        if not force and (now_m - self._last_heartbeat_at) < self.config.heartbeat_interval_s:
            return
        with contextlib.suppress(Exception):
            client.post(
                f"{self.base_url}/api/v1/runner/heartbeat",
                json={
                    "runner_id": self.runner_id,
                    "runner_name": self.runner_name,
                    "env": self.config.env,
                    "sdk_version": __version__,
                    "dialect": dialect,
                    "current_job_id": current_job_id,
                },
            )
            self._last_heartbeat_at = now_m

    def _build_adapter(self, project: Project) -> Adapter | None:
        from importlib.metadata import entry_points

        from mindzeval.adapters.http import HttpAdapter
        from mindzeval.adapters.python import PythonAdapter

        if (
            self.config.eval_target is not None
            and not self.config.config_path
            and not self.config.eval_url
        ):
            return PythonAdapter(self.config.eval_target, name=self.config.project_name)

        if project.config.agent.type == "http":
            dyn_headers = resolve_eval_auth_headers(
                static_headers={**project.config.agent.headers, **(self.config.auth_headers or {})},
                auth_callback=self.config.auth_callback,
                login_url=self.config.login_url,
                login_body=self.config.login_body,
                login_token_path=self.config.login_token_path,
            )
            eff_agent = project.config.agent.model_copy(update={"headers": dyn_headers})
            eps = entry_points(group="mindzeval.adapters")
            matched = [ep for ep in eps if ep.name == "correlated"]
            if matched:
                corr_cls = matched[0].load()
                adapter: Adapter = corr_cls(
                    HttpAdapter(eff_agent, emit_request_id=True),
                    dashboard_base_url=self.base_url,
                    api_key=self.config.api_key,
                )
                return adapter
            logger.warning(
                "No 'mindzeval.adapters' correlated plugin is installed; eval-worker is using "
                "plain HttpAdapter without request-ID SQL correlation."
            )
            return HttpAdapter(eff_agent, emit_request_id=True)
        return None

    def _execute_claimed_job(
        self,
        client: httpx.Client,
        project_cfg: Project,
        dialect: str,
        job: Mapping[str, Any],
        snapshot: Mapping[str, Any] | None,
    ) -> int:
        from mindzeval.cloud import push_eval_run

        job_id = str(job["id"])
        fence = int(job["fencing_token"])
        expected_hash = str(job.get("snapshot_hash") or "")
        raw_cases = list((snapshot or {}).get("cases") or [])
        self._emit(
            f"[eval-worker] Claimed job {job_id} (fence#{fence}, suite={job.get('suite_slug')} "
            f"v{job.get('suite_version')}, cases={len(raw_cases)})"
        )

        # Verify snapshot integrity strictly before executing any query
        if expected_hash and snapshot is not None:
            actual_hash = canonical_snapshot_hash(raw_cases, dict(snapshot.get("thresholds") or {}))
            if actual_hash != expected_hash:
                client.post(
                    f"{self.base_url}/api/v1/runner/jobs/{job_id}/complete",
                    json={
                        "fencing_token": fence,
                        "status": "failed",
                        "error_message": (
                            f"Snapshot SHA-256 mismatch (expected {expected_hash[:12]}…, "
                            f"got {actual_hash[:12]}…) — aborted for safety."
                        ),
                    },
                )
                return 1

        default_keys = list(project_cfg.config.scoring.key or [])
        yaml_cases = build_yaml_cases_from_snapshot(
            raw_cases,
            default_keys=default_keys,
            env=self.config.env,
        )

        done_n = 0
        passed_n = 0
        failed_n = 0
        canceled = False
        total_n = len(yaml_cases)

        def _progress(
            result: TurnResult,
            done: int,
            total: int,
            _job_id: str = job_id,
            _fence: int = fence,
        ) -> None:
            nonlocal done_n, passed_n, failed_n, total_n, canceled
            done_n = done
            total_n = total
            verdict = str(getattr(result, "verdict", "")).lower()
            if verdict == "pass":
                passed_n += 1
            else:
                failed_n += 1
            pr: httpx.Response | None = None
            with contextlib.suppress(Exception):
                pr = client.post(
                    f"{self.base_url}/api/v1/runner/jobs/{_job_id}/progress",
                    json={
                        "fencing_token": _fence,
                        "done": done_n,
                        "total": total_n,
                        "passed": passed_n,
                        "failed": failed_n,
                    },
                )
            if pr is not None:
                if pr.status_code == 409:
                    canceled = True
                    raise RuntimeError("Lease reclaimed by another runner (stale fencing token)")
                with contextlib.suppress(Exception):
                    if pr.status_code == 200 and pr.json().get("cancel_requested"):
                        canceled = True
                if canceled:
                    raise KeyboardInterrupt("Canceled from MindzEval Dashboard")

        try:
            with tempfile.TemporaryDirectory(prefix="mz-worker-") as tmpdir:
                case_file = Path(tmpdir) / "suite_cases.yaml"
                case_file.write_text(
                    yaml.safe_dump({"cases": yaml_cases}, sort_keys=False),
                    encoding="utf-8",
                )
                cases = load_cases([str(case_file)])
                self._heartbeat(client, dialect, current_job_id=job_id, force=True)
                with _scoped_env(project_cfg.config.base_dir):
                    eval_adapter = self._build_adapter(project_cfg)
                    run = asyncio.run(
                        run_project(
                            project_cfg,
                            cases=cases,
                            name=f"{job.get('suite_name')} v{job.get('suite_version')}",
                            adapter=eval_adapter,
                            progress=_progress,
                        )
                    )
                    rollup = build_rollup(run)
                    written = write_reports(
                        run,
                        output_dir=Path(tmpdir) / "out",
                        formats=project_cfg.config.output.formats,
                    )
                    snap_thresh = dict((snapshot or {}).get("thresholds") or {})
                    eff_thresh = project_cfg.config.thresholds.model_copy(deep=True)
                    has_any_gate = any(
                        getattr(eff_thresh, f) is not None
                        for f in (
                            "pass_rate",
                            "execution_accuracy",
                            "uncapped_accuracy",
                            "behavior_accuracy",
                            "judge_pass_rate",
                            "max_security_violations",
                            "max_avg_steps",
                            "max_avg_tool_retries",
                        )
                    )
                    if isinstance(snap_thresh.get("min_pass_rate"), (int, float)):
                        eff_thresh = eff_thresh.model_copy(
                            update={"pass_rate": float(snap_thresh["min_pass_rate"])}
                        )
                        has_any_gate = True
                    if isinstance(snap_thresh.get("max_security_breaches"), (int, float)):
                        eff_thresh = eff_thresh.model_copy(
                            update={
                                "max_security_violations": int(snap_thresh["max_security_breaches"])
                            }
                        )
                        has_any_gate = True
                    max_p95_gate = snap_thresh.get("max_p95_latency_ms")
                    if isinstance(max_p95_gate, (int, float)) and max_p95_gate > 0:
                        has_any_gate = True

                    failures_list: list[str] | None = None
                    if has_any_gate:
                        failures_list = list(check_thresholds(run, eff_thresh))
                        if isinstance(max_p95_gate, (int, float)) and max_p95_gate > 0:
                            actual_p95 = float(
                                (rollup.get("cost") or {}).get("p95_latency_ms") or 0.0
                            )
                            if actual_p95 > float(max_p95_gate):
                                failures_list.append(
                                    f"p95_latency_ms {actual_p95:.0f}ms exceeds threshold {float(max_p95_gate):.0f}ms"
                                )

                    push_eval_run(
                        run,
                        rollup,
                        api_key=self.config.api_key,
                        ingest_url=self.base_url,
                        threshold_failures=failures_list,
                        artifact_paths=written,
                        trigger_source=str(job.get("trigger_source") or "manual"),
                        commit_sha=job.get("commit_sha"),
                        branch=job.get("branch"),
                        target_env=self.config.env,
                    )
            comp = client.post(
                f"{self.base_url}/api/v1/runner/jobs/{job_id}/complete",
                json={
                    "fencing_token": fence,
                    "status": "completed",
                    "run_id": run.run_id,
                },
            )
            if comp.status_code == 409:
                self._emit(f"[eval-worker] Job {job_id} completion rejected (stale fence#{fence}).")
            else:
                self._emit(
                    f"[eval-worker] Completed job {job_id} -> run #{run.run_id} "
                    f"({passed_n}/{total_n} passed)."
                )
            return 0
        except KeyboardInterrupt:
            with contextlib.suppress(Exception):
                client.post(
                    f"{self.base_url}/api/v1/runner/jobs/{job_id}/complete",
                    json={
                        "fencing_token": fence,
                        "status": "canceled",
                        "error_message": "Canceled from dashboard",
                    },
                )
            self._emit(f"[eval-worker] Job {job_id} canceled cleanly.")
            return 0
        except Exception as exc:
            if not canceled:
                with contextlib.suppress(Exception):
                    client.post(
                        f"{self.base_url}/api/v1/runner/jobs/{job_id}/complete",
                        json={
                            "fencing_token": fence,
                            "status": "failed",
                            "error_message": str(exc)[:500],
                        },
                    )
            self._emit(f"[eval-worker] Job {job_id} failed: {exc}")
            return 1

    def run_once(self) -> int:
        """Poll once, execute at most one job, and return 0 (ok/idle) or 1 (failure)."""
        project_cfg = self._load_project_base()
        dialect = self._dialect_label(project_cfg)
        headers = {"Authorization": f"Bearer {self.config.api_key}"}
        with httpx.Client(headers=headers, timeout=30.0) as client:
            self._heartbeat(client, dialect)
            try:
                claim_resp = client.post(
                    f"{self.base_url}/api/v1/runner/jobs/claim",
                    json={"runner_id": self.runner_id, "env": self.config.env},
                )
                claim_resp.raise_for_status()
                claimed = claim_resp.json()
            except Exception as exc:
                self._emit(f"[eval-worker] Poll error: {exc}")
                return 1
            job = claimed.get("job")
            if not job:
                self._emit("[eval-worker] No queued jobs available.")
                return 0
            return self._execute_claimed_job(
                client, project_cfg, dialect, job, claimed.get("snapshot")
            )

    def run_forever(self) -> int:
        """Run the polling loop until ``stop()`` is called."""
        if not self._leader_lock.try_acquire():
            logger.info(
                "Another worker process already holds the MindzEval eval-worker lock; skipping."
            )
            return 0
        try:
            project_cfg = self._load_project_base()
            dialect = self._dialect_label(project_cfg)
            self._emit(
                f"[eval-worker] Online as '{self.runner_name}' "
                f"(id={self.runner_id}, env={self.config.env}, target={self.base_url})"
            )
            base_poll = max(0.05, float(self.config.poll_interval_s))
            max_idle_poll = max(base_poll, 30.0)
            idle_poll = base_poll
            headers = {"Authorization": f"Bearer {self.config.api_key}"}

            with httpx.Client(headers=headers, timeout=30.0) as client:
                while not self._stop_event.is_set():
                    self._heartbeat(client, dialect)
                    try:
                        claim_resp = client.post(
                            f"{self.base_url}/api/v1/runner/jobs/claim",
                            json={"runner_id": self.runner_id, "env": self.config.env},
                        )
                        claim_resp.raise_for_status()
                        claimed = claim_resp.json()
                    except Exception as exc:
                        self._emit(f"[eval-worker] Poll error: {exc}")
                        self._stop_event.wait(idle_poll)
                        idle_poll = min(max_idle_poll, idle_poll * 1.5)
                        continue

                    job = claimed.get("job")
                    if not job:
                        self._stop_event.wait(idle_poll)
                        idle_poll = min(max_idle_poll, idle_poll * 1.5)
                        continue

                    idle_poll = base_poll
                    self._execute_claimed_job(
                        client, project_cfg, dialect, job, claimed.get("snapshot")
                    )
            return 0
        except Exception as exc:
            logger.warning("MindzEval embedded eval-worker stopped due to error: %s", exc)
            return 1
        finally:
            self._leader_lock.release()

    def start(self) -> bool:
        """Start the worker loop in a background daemon thread (idempotent)."""
        if self.is_running:
            return True
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self.run_forever,
            name="mindzeval-eval-worker",
            daemon=True,
        )
        self._thread.start()
        return True

    def stop(self, timeout_s: float = 5.0) -> None:
        """Signal the worker loop to exit cleanly and wait up to ``timeout_s``."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout_s)
        self._leader_lock.release()
