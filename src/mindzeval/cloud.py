"""Lightweight HTTP client helpers for publishing MindzEval runs to a dashboard."""

from __future__ import annotations

import os
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import httpx

if TYPE_CHECKING:
    from mindzeval.runner import RunResult


def resolve_ingest_url(raw_url: str, *, kind: Literal["traces", "runs"] = "traces") -> str:
    """Normalize a dashboard or ingest URL to ``/api/v1/ingest/<kind>``."""
    cleaned = raw_url.strip().rstrip("/")
    if not cleaned:
        return ""
    if cleaned.endswith(("/api/v1/ingest/traces", "/api/v1/ingest/runs")):
        if kind == "runs" and cleaned.endswith("/api/v1/ingest/traces"):
            return cleaned[: -len("traces")] + "runs"
        if kind == "traces" and cleaned.endswith("/api/v1/ingest/runs"):
            return cleaned[: -len("runs")] + "traces"
        return cleaned
    if cleaned.endswith("/api/v1/ingest"):
        return f"{cleaned}/{kind}"
    return f"{cleaned}/api/v1/ingest/{kind}"


def _p95(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(0.95 * (len(ordered) - 1))))
    return round(float(ordered[idx]), 2)


def report_deployment_fingerprint(
    *,
    api_key: str | None = None,
    ingest_url: str | None = None,
    env: str | None = None,
    commit_sha: str | None = None,
    branch: str | None = None,
    version: str | None = None,
    timeout_s: float = 5.0,
) -> bool:
    """Opt-in startup deployment check-in deduplicated server-side across replicas."""
    eff_key = (api_key or os.environ.get("MINDZEVAL_API_KEY") or "").strip()
    raw_url = (
        ingest_url
        or os.environ.get("MINDZEVAL_INGEST_URL")
        or os.environ.get("MINDZEVAL_DASHBOARD_URL")
        or ""
    ).strip()
    if not eff_key or not raw_url:
        return False

    base = raw_url.rstrip("/")
    for suffix in ("/api/v1/ingest/traces", "/api/v1/ingest/runs", "/api/v1/ingest"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break

    eff_commit = (
        commit_sha
        or os.environ.get("MINDZEVAL_COMMIT_SHA")
        or os.environ.get("GITHUB_SHA")
        or os.environ.get("RENDER_GIT_COMMIT")
        or os.environ.get("VERCEL_GIT_COMMIT_SHA")
        or os.environ.get("FLY_IMAGE_REF")
        or os.environ.get("GIT_COMMIT")
    )
    eff_branch = (
        branch
        or os.environ.get("MINDZEVAL_BRANCH")
        or os.environ.get("GITHUB_REF_NAME")
        or os.environ.get("RENDER_GIT_BRANCH")
        or os.environ.get("VERCEL_GIT_COMMIT_REF")
        or os.environ.get("GIT_BRANCH")
    )
    if not eff_commit and not version:
        return False

    eff_env = (env or os.environ.get("MINDZEVAL_ENV") or "staging").strip().lower()
    if eff_env not in ("staging", "production"):
        eff_env = "staging"

    payload: dict[str, Any] = {
        "env": eff_env,
        "commit_sha": eff_commit,
        "branch": eff_branch,
        "version": version or os.environ.get("MINDZEVAL_RELEASE_VERSION"),
        "source": "startup_fingerprint",
    }
    try:
        with httpx.Client(
            headers={"Authorization": f"Bearer {eff_key}"}, timeout=timeout_s
        ) as client:
            resp = client.post(f"{base}/api/v1/deployments", json=payload)
            return resp.status_code < 400
    except Exception:
        return False


def push_eval_run(
    run: RunResult,
    rollup: Mapping[str, Any],
    *,
    api_key: str | None = None,
    ingest_url: str | None = None,
    threshold_failures: Sequence[str] | None = None,
    artifact_paths: Mapping[str, str | Path] | None = None,
    trigger_source: str | None = None,
    commit_sha: str | None = None,
    branch: str | None = None,
    target_env: str | None = None,
    max_turns: int = 500,
    max_artifact_bytes: int = 10 * 1024 * 1024,
    timeout_s: float = 10.0,
    transport: httpx.BaseTransport | None = None,
) -> bool:
    """Publish a ``mindzeval run`` summary, turn report, and report.py artifacts to the dashboard.

    Fails softly with a warning if unreachable so CI gates remain controlled exclusively
    by MindzEval thresholds rather than network blips.
    """
    eff_key = api_key or os.environ.get("MINDZEVAL_API_KEY")
    eff_url = (
        ingest_url
        or os.environ.get("MINDZEVAL_RUNS_INGEST_URL")
        or os.environ.get("MINDZEVAL_INGEST_URL")
    )
    if not eff_key or not eff_url:
        return False

    from mindzeval.report import turn_row

    endpoint = resolve_ingest_url(eff_url, kind="runs")
    totals = rollup.get("totals") or {}
    headline = rollup.get("headline") or {}
    safety = rollup.get("safety") or {}
    latencies = [float(r.latency_ms) for r in run.results if getattr(r, "latency_ms", None)]

    agent_cfg = run.config.agent
    agent_target = str(
        getattr(agent_cfg, "target", None)
        or getattr(agent_cfg, "url", None)
        or getattr(agent_cfg, "tool_name", None)
        or getattr(agent_cfg, "command", None)
        or agent_cfg.type
    )
    datasets = ", ".join(str(d) for d in (run.config.datasets or [])) or "cases.yaml"

    serialized_turns: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}
    capture_gaps: list[dict[str, str]] = []
    for result in run.results[: max(0, max_turns)]:
        row = turn_row(result)
        for sql_key in ("sql", "reference_sql"):
            val = row.get(sql_key)
            if isinstance(val, str) and len(val) > 16384:
                row[sql_key] = val[:16384] + "..."
        for text_key in ("answer", "reason", "missing_examples", "extra_examples"):
            val = row.get(text_key)
            if isinstance(val, str) and len(val) > 1500:
                row[text_key] = val[:1500] + "..."
        trace_meta = (
            dict(result.response.trace)
            if result.response is not None and isinstance(result.response.trace, Mapping)
            else {}
        )
        sql_source = str(
            trace_meta.get("sql_source")
            or ("direct" if (result.response and result.response.sql) else "http_only")
        )
        source_counts[sql_source] = source_counts.get(sql_source, 0) + 1
        row["sql_source"] = sql_source
        if trace_meta.get("_trace_id"):
            row["trace_id"] = str(trace_meta["_trace_id"])
        if trace_meta.get("_request_id"):
            row["request_id"] = str(trace_meta["_request_id"])
        if trace_meta.get("correlation_miss"):
            row["correlation_miss"] = True
        cause_val = str(row.get("cause") or "")
        verdict_val = str(row.get("verdict") or "")
        if verdict_val == "FAIL" and (
            cause_val in ("invalid_response", "missing_output")
            or (cause_val == "missing_columns" and sql_source == "http_only")
            or (cause_val in ("no_single_value", "wrong_groups") and sql_source == "http_only")
        ):
            row["failure_kind"] = "capture_gap"
            capture_gaps.append(
                {
                    "case_id": str(row.get("case_id") or ""),
                    "cause": cause_val,
                    "sql_source": sql_source,
                    "reason": str(row.get("reason") or "")[:240],
                }
            )
        elif verdict_val == "FAIL":
            row["failure_kind"] = "agent_failure"
        serialized_turns.append(row)

    summary_dict = dict(rollup)
    if source_counts:
        correlated_sources = [s for s in source_counts if s not in ("direct", "http_only")]
        if correlated_sources:
            primary_source = max(correlated_sources, key=lambda s: source_counts[s])
        elif source_counts.get("direct", 0) > 0:
            primary_source = "direct"
        else:
            primary_source = "http_only"
        summary_dict["capture"] = {
            "primary_source": primary_source,
            "sources": source_counts,
            "capture_gap_count": len(capture_gaps),
            "capture_gaps": capture_gaps,
        }

    eff_commit = (
        commit_sha
        or os.environ.get("MINDZEVAL_COMMIT_SHA")
        or os.environ.get("GITHUB_SHA")
        or os.environ.get("GIT_COMMIT")
        or os.environ.get("RENDER_GIT_COMMIT")
    )
    eff_branch = (
        branch
        or os.environ.get("MINDZEVAL_BRANCH")
        or os.environ.get("GITHUB_REF_NAME")
        or os.environ.get("GIT_BRANCH")
    )
    eff_trigger = trigger_source or ("ci" if os.environ.get("CI") else "cli")
    eff_env = target_env or os.environ.get("MINDZEVAL_ENV")

    failures_list = [str(f) for f in (threshold_failures or ())]
    payload: dict[str, Any] = {
        "run_id": run.run_id,
        "created_at": run.finished_at or run.started_at,
        "dataset": datasets,
        "agent_target": agent_target,
        "total_turns": int(totals.get("turns") or len(run.results)),
        "pass_rate": float(headline.get("pass_rate") or 0.0),
        "execution_accuracy": float(headline.get("execution_accuracy") or 0.0),
        "uncapped_accuracy": (
            float(headline["uncapped_accuracy"])
            if headline.get("uncapped_accuracy") is not None
            else None
        ),
        "behavior_accuracy": float(headline.get("behavior_accuracy") or 0.0),
        "security_breaches": int(
            safety.get("security_breaches") or safety.get("turns_with_violations") or 0
        ),
        "p95_latency_ms": _p95(latencies),
        "summary": summary_dict,
        "turns": serialized_turns,
        "thresholds": (
            {
                "passed": len(failures_list) == 0,
                "failures": failures_list,
            }
            if threshold_failures is not None
            else None
        ),
        "trigger_source": eff_trigger,
        "commit_sha": eff_commit,
        "branch": eff_branch,
        "target_env": eff_env,
    }

    try:
        with httpx.Client(
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {eff_key.strip()}",
            },
            timeout=timeout_s,
            transport=transport,
        ) as client:
            resp = client.post(endpoint, json=payload)
            resp.raise_for_status()

            if artifact_paths:
                artifacts_endpoint = f"{endpoint}/{run.run_id}/artifacts"
                mime_map = {
                    "json": "application/json; charset=utf-8",
                    "csv": "text/csv; charset=utf-8",
                    "html": "text/html; charset=utf-8",
                }
                for raw_fmt, raw_path in artifact_paths.items():
                    fmt = str(raw_fmt).strip().lower()
                    if fmt not in mime_map or raw_path is None:
                        continue
                    fp = Path(raw_path)
                    if not fp.is_file():
                        continue
                    try:
                        if fp.stat().st_size > max_artifact_bytes:
                            warnings.warn(
                                f"MindzEval skipped uploading {fmt} artifact ({fp.name}) over {max_artifact_bytes} bytes",
                                stacklevel=2,
                            )
                            continue
                        content = fp.read_text(encoding="utf-8")
                        art_resp = client.post(
                            artifacts_endpoint,
                            json={
                                "format": fmt,
                                "content": content,
                                "content_type": mime_map[fmt],
                            },
                        )
                        art_resp.raise_for_status()
                    except Exception as art_exc:
                        warnings.warn(
                            f"MindzEval could not upload {fmt} artifact to {artifacts_endpoint}: {art_exc}",
                            stacklevel=2,
                        )
        return True
    except Exception as exc:
        warnings.warn(
            f"MindzEval could not push CI run to dashboard ({endpoint}): {exc}", stacklevel=2
        )
        return False
