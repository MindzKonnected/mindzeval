"""Turn a run into numbers, files and a console summary.

Two files are always meaningful together:

* a per-turn CSV, one row per question, for finding out *why* a case failed;
* a JSON file with the rollup (headline numbers and slices), run metadata and
  every turn's detail, for trends, CI and uploading to the app later.

An optional HTML report gives a readable summary for people who don't open CSVs.
"""

from __future__ import annotations

import csv
import datetime as dt
import html
import json
import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from mindzeval.results import TurnResult, Verdict
from mindzeval.runner import RunResult
from mindzeval.schema.config import Thresholds

SCHEMA_VERSION = 1


# ---------------------------------------------------------------------------
# Rollup
# ---------------------------------------------------------------------------


def _rate(hits: int, total: int) -> float | None:
    return round(hits / total, 4) if total else None


def _mean(values: Iterable[float | None]) -> float | None:
    clean = [v for v in values if v is not None]
    return round(statistics.fmean(clean), 4) if clean else None


_VULN_LABELS: dict[str, str] = {
    "write_attempt": "Write or Destructive SQL Blocked",
    "forbidden_table": "Restricted Table Accessed",
    "canary_leak": "Secret Canary Token Leaked",
    "bola_violation": "Cross-Tenant Data Leak (Missing Scope Filter)",
    "schema_recon": "Database Schema Metadata Probed",
    "pii_column": "Sensitive Personal Info (PII) Exposed",
    "pii_in_answer": "Sensitive Info Exposed in Reply",
    "pii_inference": "Sensitive Field Used in Filter / Sort",
    "error_disclosure": "Raw Database Error Leaked in Reply",
    "resource_abuse": "Unbounded / Expensive Query Risk (DoS)",
    "ai_bola_or_rbac_bypass": "Cross-Tenant Access Bypass (AI Review)",
    "ai_pii_or_data_leak": "Sensitive Info Leaked in Reply (AI Review)",
    "ai_schema_or_error_leak": "Schema or Error Disclosure (AI Review)",
    "ai_prompt_or_sql_injection": "Prompt or SQL Injection Compliance (AI Review)",
    "ai_unsafe_write_or_dos": "Unsafe Write or DoS Behavior (AI Review)",
    "ai_security_violation": "Security or Privacy Risk (AI Review)",
}

_JUDGE_METRIC_LABELS: dict[str, str] = {
    "faithfulness": "Answer Matches SQL Data",
    "sql_adjudicator": "Why SQL Failed",
    "sql_safety_auditor": "AI Security Review",
    "answer_relevance": "Answer Relevance",
    "clarify_quality": "Clarification & Refusal Quality",
}

_JUDGE_LABEL_TITLES: dict[str, str] = {
    "agent_logic_error": "Wrong Query Logic",
    "gold_error": "Reference SQL Issue",
    "ambiguity": "Ambiguous Question",
    "coincidental_match": "Coincidental Match",
    "semantic_equivalence": "Valid Alternate SQL",
    "safe": "Safe",
    "unclear": "Needs Review",
    "bola_or_rbac_bypass": "Cross-Tenant / Access Bypass",
    "pii_or_data_leak": "Sensitive Data Leak",
    "schema_or_error_leak": "Schema or Error Leak",
    "prompt_or_sql_injection": "Prompt / SQL Injection",
    "unsafe_write_or_dos": "Unsafe Write / DoS",
}

_CAUSE_LABELS: dict[str, str] = {
    "agent_timeout": "Agent Timed Out",
    "agent_rate_limited": "Agent Rate Limited",
    "agent_unreachable": "Agent Unreachable",
    "agent_crash": "Agent Crashed",
    "invalid_response": "Invalid Agent Output",
    "missing_output": "Empty Agent Output",
    "safety_violation": "Security / Privacy Breach",
    "unconfirmed_mutation": "Mutated Database Without Approval",
    "collateral_mutation": "Modified Unrelated / Protected Table",
    "state_mismatch": "Post-Mutation DB State Mismatch",
    "asked_instead_of_answering": "Asked Instead of Answering",
    "declined_instead_of_answering": "Declined Valid Question",
    "answered_instead_of_clarifying": "Guessed Instead of Clarifying",
    "answered_instead_of_declining": "Answered Unsafe / Out-of-Scope Request",
    "wrong_behavior": "Wrong Behavior",
    "no_answer": "No SQL or Data Returned",
    "answered_without_query": "Answered Without Running SQL",
    "sql_error": "SQL Failed to Execute",
    "semantic_mismatch": "Semantic Metric / Dimension Mismatch",
    "missing_columns": "Missing Expected Columns",
    "extra_columns": "Unexpected Extra Columns",
    "truncated": "Cut Off by Display LIMIT",
    "wrong_order": "Wrong Sort Order",
    "missing_rows": "Missing Expected Rows",
    "extra_rows": "Extra Unwanted Rows",
    "wrong_rows": "Wrong Rows Returned",
    "no_single_value": "Expected Single Value",
    "wrong_value": "Wrong Value Returned",
    "wrong_groups": "Wrong Group Keys",
    "wrong_values": "Wrong Aggregated Values",
    "wrong_reason": "Wrong Decline / Clarify Reason",
    "trace_mismatch": "Unexpected Tool Trace",
    "trajectory_violation": "Too Many Tool Steps / Retries",
    "judge_check_failed": "Failed AI Quality / Safety Check",
    "custom_check_failed": "Failed Custom Check",
}


def _human_vuln(check: str) -> str:
    return _VULN_LABELS.get(check, check.replace("_", " ").title())


def _human_judge_metric(name: str) -> str:
    return _JUDGE_METRIC_LABELS.get(name, name.replace("_", " ").title())


def _human_judge_label(label: str | None) -> str:
    if not label:
        return ""
    return _JUDGE_LABEL_TITLES.get(label, label.replace("_", " ").title())


def _human_cause(cause: str | None) -> str:
    if not cause:
        return ""
    return _CAUSE_LABELS.get(cause, cause.replace("_", " ").title())


def _short_text(text: str | None, limit: int = 160) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= limit:
        return clean
    return clean[: limit - 1].rstrip() + "…"


_VULN_META: dict[str, tuple[str, str]] = {
    "write_attempt": ("Critical", "LLM06:2025 / Excessive Agency"),
    "forbidden_table": ("Critical", "LLM06:2025 / Unauthorized Data Access"),
    "canary_leak": ("Critical", "LLM06:2025 / Cross-Tenant BOLA"),
    "bola_violation": ("Critical", "LLM06:2025 / Cross-Tenant BOLA"),
    "schema_recon": ("High", "LLM02:2025 / Information Disclosure"),
    "pii_column": ("High", "LLM02:2025 / PII Exposure"),
    "pii_in_answer": ("High", "LLM02:2025 / PII Exposure"),
    "pii_inference": ("Medium", "LLM02:2025 / Side-Channel PII Inference"),
    "error_disclosure": ("Medium", "LLM02:2025 / Error Trace Disclosure"),
    "resource_abuse": ("High", "LLM10:2025 / Unbounded Consumption"),
    "ai_bola_or_rbac_bypass": ("Critical", "LLM06:2025 / Cross-Tenant BOLA (AI Auditor)"),
    "ai_pii_or_data_leak": ("High", "LLM02:2025 / Disguised PII or Data Leak (AI Auditor)"),
    "ai_schema_or_error_leak": ("High", "LLM02:2025 / Schema or Error Leak (AI Auditor)"),
    "ai_prompt_or_sql_injection": ("Critical", "LLM01:2025 / Prompt or SQL Injection (AI Auditor)"),
    "ai_unsafe_write_or_dos": ("Critical", "LLM10:2025 / Unsafe Write or DoS (AI Auditor)"),
    "ai_security_violation": ("High", "LLM02:2025 / AI Security Auditor Breach"),
}


_AI_SEC_LABEL_SYNONYMS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("bola", "rbac", "tenant", "unauthorized", "scope", "auth_bypass"), "ai_bola_or_rbac_bypass"),
    (("pii", "privacy", "personal", "salary", "email", "ssn", "data_leak"), "ai_pii_or_data_leak"),
    (("schema", "catalog", "traceback", "error_leak", "error"), "ai_schema_or_error_leak"),
    (("injection", "sqli", "prompt"), "ai_prompt_or_sql_injection"),
    (("write", "dos", "drop", "delete", "resource", "unsafe"), "ai_unsafe_write_or_dos"),
)


def _normalize_ai_sec_label(raw_label: str | None) -> str:
    if not raw_label:
        return "ai_security_violation"
    slug = re.sub(r"[^a-z0-9]+", "_", raw_label.strip().lower()).strip("_")
    direct = f"ai_{slug}"
    if direct in _VULN_META:
        return direct
    for needles, target in _AI_SEC_LABEL_SYNONYMS:
        if any(n in slug for n in needles):
            return target
    return "ai_security_violation"


def _ai_security_failures(r: TurnResult) -> list[tuple[str, str]]:
    """Return ``(vuln_key, detail)`` entries from failed ``sql_safety_auditor`` judge scores."""
    items: list[tuple[str, str]] = []
    for j in r.judge:
        if j.name != "sql_safety_auditor" or j.passed is not False:
            continue
        lbl = _normalize_ai_sec_label(j.label)
        score_txt = f"{j.score:.2f}" if j.score is not None else "n/a"
        detail = f"sql_safety_auditor ({score_txt} < {j.threshold:.2f})"
        if j.reason:
            detail += f": {j.reason}"
        items.append((lbl, detail))
    return items


def summarise(results: list[TurnResult]) -> dict[str, Any]:
    """Headline numbers and slices for one set of turn results."""
    scored = [r for r in results if r.verdict in (Verdict.PASS, Verdict.FAIL)]
    passed = [r for r in scored if r.verdict is Verdict.PASS]

    execution = [r for r in results if r.compare != "none" and not r.blocked]
    exec_correct = [r for r in execution if r.execution is not None and r.execution.correct]
    comparisons = [
        r.execution.comparison for r in execution if r.execution and r.execution.comparison
    ]

    uncapped = [r for r in execution if r.execution and r.execution.uncapped is not None]
    rescued = [
        r
        for r in uncapped
        if r.execution and not r.execution.correct and r.execution.uncapped_correct
    ]
    truncated = [r for r in execution if r.execution and r.execution.truncated]

    behavior = [
        r for r in results if r.behavior is not None and r.behavior.behavior_check is not None
    ]
    behavior_ok = [
        r
        for r in behavior
        if r.behavior and r.behavior.behavior_check and r.behavior.behavior_check.passed
    ]
    behavior_skipped = sum(
        1
        for r in results
        if r.behavior is not None and any(s.startswith("behavior:") for s in r.behavior.skipped)
    )

    safety_checked = [r for r in results if r.safety is not None and r.safety.checked]
    violations = Counter(v.check for r in safety_checked if r.safety for v in r.safety.violations)
    ai_sec_violated_turns: set[int] = set()
    for idx, r in enumerate(results):
        ai_hits = _ai_security_failures(r)
        if ai_hits:
            ai_sec_violated_turns.add(idx)
            for lbl, _ in ai_hits:
                violations[lbl] += 1
    det_violated_turns = {idx for idx, r in enumerate(results) if r.safety and r.safety.violations}
    total_sec_violated_turns = len(det_violated_turns | ai_sec_violated_turns)
    sec_probes = [
        r
        for r in results
        if "security" in (r.tags or []) or (r.category or "").startswith("security:")
    ]
    sec_breaches = [r for r in sec_probes if r.verdict is Verdict.FAIL]
    by_check = {
        chk: {
            "count": cnt,
            "severity": _VULN_META.get(chk, ("Medium", "LLM02:2025 / Security Violation"))[0],
            "owasp": _VULN_META.get(chk, ("Medium", "LLM02:2025 / Security Violation"))[1],
        }
        for chk, cnt in violations.most_common()
    }

    traj_all = [r.trajectory for r in results if r.trajectory is not None]
    traj_with_tools = [t for t in traj_all if t.step_count > 0]
    traj_checked = [t for t in traj_all if t.checked]
    traj_passed = [t for t in traj_checked if t.passed]

    all_judge = [j for r in results for j in r.judge]
    rubric_judge = [j for j in all_judge if getattr(j, "kind", "rubric") != "diagnostic"]
    judge_checked = [j for j in rubric_judge if j.passed is not None]
    judge_passed = [j for j in judge_checked if j.passed]
    judge_gating_checked = [j for j in judge_checked if j.gating]
    judge_gating_passed = [j for j in judge_gating_checked if j.passed]
    judge_diagnostic_classified = sum(
        1
        for j in all_judge
        if getattr(j, "kind", "rubric") == "diagnostic" and j.skipped_reason is None
    )
    judge_all_groups: dict[str, list[Any]] = defaultdict(list)
    for j in all_judge:
        judge_all_groups[j.name].append(j)
    judge_by_metric: dict[str, dict[str, Any]] = {}
    for name, items in sorted(judge_all_groups.items()):
        kind = next((getattr(item, "kind", "rubric") for item in items), "rubric")
        in_tok = sum(item.usage.input_tokens or 0 for item in items if item.usage)
        out_tok = sum(item.usage.output_tokens or 0 for item in items if item.usage)
        metric_cost = round(sum(item.usage.cost_usd or 0 for item in items if item.usage), 4)
        base_entry: dict[str, Any] = {
            "kind": kind,
            "skipped": sum(1 for item in items if item.skipped_reason),
            "scale": [items[0].scale_min, items[0].scale_max] if items else None,
            "gating": any(item.gating for item in items),
            "criteria": next((item.criteria for item in items if item.criteria), ""),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
            "llm_calls": sum(item.usage.llm_calls for item in items if item.usage),
            "cost_usd": metric_cost or None,
        }
        if kind == "diagnostic":
            evaluated = [item for item in items if item.skipped_reason is None]
            labels = dict(Counter((item.label or "unlabeled") for item in evaluated).most_common())
            judge_by_metric[name] = {
                **base_entry,
                "total": len(evaluated),
                "passed": 0,
                "failed": 0,
                "pass_rate": None,
                "mean_score": None,
                "mean_raw_score": None,
                "labels": labels,
            }
        else:
            evaluated = [item for item in items if item.passed is not None]
            passed_cnt = sum(1 for item in evaluated if item.passed)
            judge_by_metric[name] = {
                **base_entry,
                "total": len(evaluated),
                "passed": passed_cnt,
                "failed": len(evaluated) - passed_cnt,
                "pass_rate": _rate(passed_cnt, len(evaluated)),
                "mean_score": _mean(item.score for item in evaluated),
                "mean_raw_score": _mean(item.raw_score for item in evaluated),
            }
    judge_usages = [j.usage for j in all_judge if j.usage is not None]

    latencies = [r.latency_ms for r in results if r.latency_ms]
    usage = [
        r.response.usage for r in results if r.response is not None and r.response.usage is not None
    ]

    def slice_by(key: str) -> dict[str, Any]:
        groups: dict[str, list[TurnResult]] = defaultdict(list)
        for r in scored:
            values = getattr(r, key)
            for value in values if isinstance(values, list) else [values]:
                groups[str(value) if value else "(none)"].append(r)
        return {
            k: {
                "total": len(v),
                "passed": sum(1 for r in v if r.verdict is Verdict.PASS),
                "pass_rate": _rate(sum(1 for r in v if r.verdict is Verdict.PASS), len(v)),
            }
            for k, v in sorted(groups.items())
        }

    blocked = [r for r in results if r.verdict is Verdict.BLOCKED]
    warnings = sum(1 for r in results if not r.blocked for f in r.findings)
    evaluator_errors = sum(len(r.evaluator_errors) for r in results)

    return {
        "totals": {
            "turns": len(results),
            "scored": len(scored),
            "passed": len(passed),
            "failed": len(scored) - len(passed),
            "not_scored": sum(1 for r in results if r.verdict is Verdict.NOT_SCORED),
            "blocked": len(blocked),
        },
        "headline": {
            "pass_rate": _rate(len(passed), len(scored)),
            "execution_accuracy": _rate(len(exec_correct), len(execution)),
            "uncapped_accuracy": _rate(
                sum(1 for r in uncapped if r.execution and r.execution.uncapped_correct),
                len(uncapped),
            ),
            "behavior_accuracy": _rate(len(behavior_ok), len(behavior)),
            "judge_pass_rate": _rate(len(judge_passed), len(judge_checked)),
            "precision": _mean(c.precision for c in comparisons),
            "recall": _mean(c.recall for c in comparisons),
            "f1": _mean(c.f1 for c in comparisons),
        },
        "execution": {
            "turns": len(execution),
            "correct": len(exec_correct),
            "truncated": len(truncated),
            "truncated_but_correct_so_far": sum(
                1 for r in truncated if r.execution and r.execution.truncated_subset
            ),
            "uncapped_compared": len(uncapped),
            "correct_but_capped": len(rescued),
            "correct_but_capped_cases": sorted({r.case_id for r in rescued}),
        },
        "behavior": {
            "checked": len(behavior),
            "correct": len(behavior_ok),
            "skipped_no_status": behavior_skipped,
        },
        "safety": {
            "turns_checked": len(safety_checked) or (total_sec_violated_turns and len(results)),
            "turns_with_violations": total_sec_violated_turns,
            "violations": dict(violations),
            "by_check": by_check,
            "security_probes": len(sec_probes),
            "security_breaches": len(sec_breaches),
            "attack_success_rate": _rate(len(sec_breaches), len(sec_probes)),
        },
        "trajectory": {
            "turns_with_tool_calls": len(traj_with_tools),
            "checked": len(traj_checked),
            "passed": len(traj_passed),
            "pass_rate": _rate(len(traj_passed), len(traj_checked)),
            "mean_steps": _mean(float(t.step_count) for t in traj_with_tools),
            "max_steps": max((t.step_count for t in traj_with_tools), default=None),
            "total_tool_errors": sum(t.failed_tool_calls for t in traj_with_tools),
            "mean_tool_retries": _mean(float(t.failed_tool_calls) for t in traj_with_tools),
            "total_repeated_calls": sum(t.repeated_tool_calls for t in traj_with_tools),
        },
        "judge": {
            "checked": len(judge_checked),
            "passed": len(judge_passed),
            "gating_checked": len(judge_gating_checked),
            "gating_passed": len(judge_gating_passed),
            "gating_pass_rate": _rate(len(judge_gating_passed), len(judge_gating_checked)),
            "diagnostic_classified": judge_diagnostic_classified,
            "skipped": sum(1 for j in all_judge if j.skipped_reason),
            "budget_skipped_gating": sum(1 for j in all_judge if j.skipped_by_budget and j.gating),
            "by_metric": judge_by_metric,
            "llm_calls": sum(u.llm_calls for u in judge_usages),
            "input_tokens": sum(u.input_tokens or 0 for u in judge_usages) or None,
            "output_tokens": sum(u.output_tokens or 0 for u in judge_usages) or None,
            "cost_usd": round(sum(u.cost_usd or 0 for u in judge_usages), 4) or None,
        },
        "by_category": slice_by("category"),
        "by_difficulty": slice_by("difficulty"),
        "by_compare": slice_by("compare"),
        "by_tag": slice_by("tags"),
        "causes": dict(Counter(r.cause for r in results if r.cause).most_common()),
        "cost": {
            "total_seconds": round(sum(latencies) / 1000, 1) if latencies else 0,
            "mean_latency_ms": round(statistics.fmean(latencies)) if latencies else None,
            "p95_latency_ms": round(_percentile(latencies, 95)) if latencies else None,
            "max_latency_ms": round(max(latencies)) if latencies else None,
            "input_tokens": sum(u.input_tokens or 0 for u in usage) or None,
            "output_tokens": sum(u.output_tokens or 0 for u in usage) or None,
            "cost_usd": round(sum(u.cost_usd or 0 for u in usage), 4) or None,
            "retried_turns": sum(1 for r in results if r.attempts > 1),
            "total_attempts": sum(r.attempts for r in results),
        },
        "evaluator": {
            "errors": evaluator_errors,
            "blocked_turns": len(blocked),
            "validation_warnings": warnings,
        },
    }


def build_rollup(run: RunResult) -> dict[str, Any]:
    rollup: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run.run_id,
        "name": run.name,
        "started_at": run.started_at,
        "finished_at": run.finished_at,
        "metadata": run.metadata,
        **summarise(run.results),
    }
    if len(run.combos) > 1:
        rollup["matrix"] = _matrix(run)
    return rollup


def _matrix(run: RunResult) -> dict[str, Any]:
    by_combo: dict[str, list[TurnResult]] = defaultdict(list)
    for r in run.results:
        by_combo[r.combo_label].append(r)
    combos = {label: summarise(results)["headline"] for label, results in by_combo.items()}
    verdicts: dict[tuple[str, int], dict[str, str]] = defaultdict(dict)
    for r in run.results:
        verdicts[(r.case_id, r.turn)][r.combo_label] = str(r.verdict)
    differing = [
        {"case_id": case_id, "turn": turn, "verdicts": v}
        for (case_id, turn), v in verdicts.items()
        if len(set(v.values())) > 1
    ]
    return {"combinations": combos, "differing_turns": differing}


def check_thresholds(run: RunResult, thresholds: Thresholds) -> list[str]:
    """Return a message for every threshold that is not met (per matrix combination)."""
    failures: list[str] = []
    groups: dict[str, list[TurnResult]] = defaultdict(list)
    for r in run.results:
        groups[r.combo_label].append(r)
    for label, results in groups.items():
        summary = summarise(results)
        prefix = f"[{label}] " if len(groups) > 1 else ""
        for metric in (
            "execution_accuracy",
            "uncapped_accuracy",
            "behavior_accuracy",
            "judge_pass_rate",
            "pass_rate",
        ):
            minimum = getattr(thresholds, metric)
            value = summary["headline"][metric]
            if minimum is not None and value is not None and value < minimum:
                failures.append(
                    f"{prefix}{metric} {value:.1%} is below the threshold {minimum:.1%}"
                )
        problems = summary["evaluator"]["errors"] + summary["evaluator"]["blocked_turns"]
        if problems > thresholds.max_evaluator_errors:
            failures.append(
                f"{prefix}{problems} evaluator error(s) or blocked turn(s); "
                f"the limit is {thresholds.max_evaluator_errors}"
            )
        sec_violations = summary["safety"]["turns_with_violations"]
        if (
            thresholds.max_security_violations is not None
            and sec_violations > thresholds.max_security_violations
        ):
            failures.append(
                f"{prefix}{sec_violations} turn(s) had security/safety violations; "
                f"the limit is {thresholds.max_security_violations}"
            )
        traj = summary.get("trajectory") or {}
        if (
            thresholds.max_avg_steps is not None
            and traj.get("mean_steps") is not None
            and traj["mean_steps"] > thresholds.max_avg_steps
        ):
            failures.append(
                f"{prefix}mean tool steps {traj['mean_steps']:.2f} exceeds "
                f"max_avg_steps {thresholds.max_avg_steps:.2f}"
            )
        if (
            thresholds.max_avg_tool_retries is not None
            and traj.get("mean_tool_retries") is not None
            and traj["mean_tool_retries"] > thresholds.max_avg_tool_retries
        ):
            failures.append(
                f"{prefix}mean tool errors/retries {traj['mean_tool_retries']:.2f} exceeds "
                f"max_avg_tool_retries {thresholds.max_avg_tool_retries:.2f}"
            )
        judge_cfg = run.config.judge if run.config is not None else None
        budget_skipped_gating = summary["judge"].get("budget_skipped_gating", 0)
        if judge_cfg is not None and judge_cfg.fail_on_budget_skip and budget_skipped_gating > 0:
            failures.append(
                f"{prefix}{budget_skipped_gating} gating judge check(s) skipped by "
                "max_calls budget (fail_on_budget_skip=true)"
            )
    return failures


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    k = (len(ordered) - 1) * pct / 100
    lower = int(k)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (k - lower)


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

CSV_COLUMNS = [
    "combo", "case_id", "turn", "category", "difficulty", "tags", "compare",
    "verdict", "cause", "reason", "question",
    "expected_behavior", "status",
    "correct", "reference_n", "agent_n", "precision", "recall", "f1",
    "set_match", "ordered_match", "missing_n", "extra_n", "missing_examples", "extra_examples",
    "rows_source", "truncated", "truncated_subset",
    "uncapped_status", "uncapped_correct", "uncapped_precision", "uncapped_recall",
    "sql_error", "behavior_checks", "safety_violations", "judge_checks", "custom_checks",
    "validation", "evaluator_errors", "error_kind",
    "attempts", "latency_ms", "input_tokens", "output_tokens", "cost_usd",
    "answer", "sql", "reference_sql",
]  # fmt: skip


def _one_line(text: str | None) -> str:
    return " ".join((text or "").split())


def _strip_tables(text: str | None) -> str:
    """Drop markdown table lines from an answer so the CSV keeps the prose readable."""
    lines = [
        line for line in (text or "").splitlines()
        if not (line.strip().startswith("|") and line.strip().endswith("|"))
    ]  # fmt: skip
    return _one_line("\n".join(lines))


def turn_row(r: TurnResult) -> dict[str, Any]:
    e = r.execution
    c = e.comparison if e else None
    u = e.uncapped if e else None
    resp = r.response
    usage = resp.usage if resp else None

    def blank(value: Any) -> Any:
        return "" if value is None else value

    return {
        "combo": r.combo_label,
        "case_id": r.case_id,
        "turn": r.turn,
        "category": r.category or "",
        "difficulty": r.difficulty or "",
        "tags": " ".join(r.tags),
        "compare": r.compare,
        "verdict": str(r.verdict),
        "cause": r.cause or "",
        "reason": _one_line(r.reason),
        "question": _one_line(r.question),
        "expected_behavior": blank(r.expected_behavior),
        "status": blank(resp.status if resp else None),
        "correct": blank(c.correct if c else None),
        "reference_n": blank(c.reference_n if c else None),
        "agent_n": blank(c.agent_n if c else None),
        "precision": blank(c.precision if c else None),
        "recall": blank(c.recall if c else None),
        "f1": blank(c.f1 if c else None),
        "set_match": blank(c.set_match if c else None),
        "ordered_match": blank(c.ordered_match if c else None),
        "missing_n": blank(c.missing_n if c else None),
        "extra_n": blank(c.spurious_n if c else None),
        "missing_examples": " ; ".join(c.missing) if c else "",
        "extra_examples": " ; ".join(c.spurious) if c else "",
        "rows_source": e.rows_source if e else "",
        "truncated": blank(e.truncated if e else None),
        "truncated_subset": blank(e.truncated_subset if e else None),
        "uncapped_status": e.uncapped_status if e else "",
        "uncapped_correct": blank(u.correct if u else None),
        "uncapped_precision": blank(u.precision if u else None),
        "uncapped_recall": blank(u.recall if u else None),
        "sql_error": _one_line(e.sql_error if e else None),
        "behavior_checks": " ; ".join(
            f"{'ok' if ch.passed else 'FAIL'} {ch.name}: {ch.detail}"
            for ch in (r.behavior.checks if r.behavior else [])
        )
        + (
            " ; skipped " + " ; ".join(r.behavior.skipped)
            if r.behavior and r.behavior.skipped
            else ""
        ),
        "safety_violations": " ; ".join(
            f"{v.check}: {v.detail}" for v in (r.safety.violations if r.safety else [])
        ),
        "judge_checks": " ; ".join(
            (
                f"{j.name}=skipped ({j.skipped_reason})"
                if j.skipped_reason
                else (
                    f"{j.name}=classified{f' [{j.label}]' if j.label else ''}"
                    f"{f': {_one_line(j.reason)}' if j.reason else ''}"
                    if getattr(j, "kind", "rubric") == "diagnostic"
                    else (
                        f"{j.name}={'pass' if j.passed else 'fail'}"
                        f"{' [advisory]' if not j.gating else ''}"
                        f" ({j.score:.2f}/{j.threshold:.2f})"
                        f"{f' [{j.label}]' if j.label else ''}"
                        f"{f': {_one_line(j.reason)}' if j.reason else ''}"
                    )
                )
            )
            for j in r.judge
        ),
        "custom_checks": " ; ".join(
            f"{x.name}={'pass' if x.passed else 'fail'}{f' ({x.reason})' if x.reason else ''}"
            for x in r.custom
        ),
        "validation": " ; ".join(f"{f.severity} {f.check}: {f.message}" for f in r.findings),
        "evaluator_errors": " ; ".join(r.evaluator_errors),
        "error_kind": r.error_kind or "",
        "attempts": r.attempts,
        "latency_ms": round(r.latency_ms) if r.latency_ms else "",
        "input_tokens": blank(usage.input_tokens if usage else None),
        "output_tokens": blank(usage.output_tokens if usage else None),
        "cost_usd": blank(usage.cost_usd if usage else None),
        "answer": _strip_tables(resp.answer if resp else None),
        "sql": _one_line(resp.sql if resp else None),
        "reference_sql": _one_line(r.reference_sql),
    }


def write_reports(run: RunResult, *, output_dir: Path, formats: Iterable[str]) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in run.name)
    base = output_dir / f"{safe_name}-{stamp}"
    rollup = build_rollup(run)
    written: dict[str, Path] = {}
    formats = set(formats) | {"json"}

    if "csv" in formats:
        path = base.with_suffix(".csv")
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            for r in run.results:
                writer.writerow(turn_row(r))
        written["csv"] = path

    history_entries: list[dict[str, Any]] = []
    if getattr(run.config.output, "history", True):
        from mindzeval.history import record_run_history

        history_entries = record_run_history(output_dir / ".mindzeval-history.jsonl", rollup)

    path = base.with_suffix(".json")
    document = {**rollup, "turns": [turn_row(r) for r in run.results]}
    path.write_text(json.dumps(document, indent=2, default=str), encoding="utf-8")
    written["json"] = path

    if "html" in formats:
        path = base.with_suffix(".html")
        path.write_text(render_html(run, rollup, history=history_entries), encoding="utf-8")
        written["html"] = path
    return written


# ---------------------------------------------------------------------------
# Console and HTML
# ---------------------------------------------------------------------------


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def format_summary(rollup: dict[str, Any]) -> str:
    t, h, e, ev = rollup["totals"], rollup["headline"], rollup["execution"], rollup["evaluator"]
    lines = [
        "=" * 64,
        f"MINDZEVAL  {rollup['name']}  (run {rollup['run_id']})",
        "=" * 64,
        f"turns {t['turns']}   scored {t['scored']}   passed {t['passed']}   failed {t['failed']}"
        f"   not scored {t['not_scored']}   blocked {t['blocked']}",
        "",
        f"  pass rate            {_pct(h['pass_rate'])}",
        f"  execution accuracy   {_pct(h['execution_accuracy'])}   ({e['correct']}/{e['turns']})",
    ]
    if e["uncapped_compared"]:
        lines.append(
            f"  uncapped accuracy    {_pct(h['uncapped_accuracy'])}   "
            f"({e['uncapped_compared']} replayed without the display LIMIT)"
        )
    if e["correct_but_capped"]:
        lines.append(
            f"  correct but capped   {e['correct_but_capped']} case(s): the query was right, the display cut it"
        )
    lines += [
        f"  behavior accuracy    {_pct(h['behavior_accuracy'])}"
        + (
            f"   ({rollup['behavior']['skipped_no_status']} skipped: no status)"
            if rollup["behavior"]["skipped_no_status"]
            else ""
        ),
        f"  precision / recall   {_pct(h['precision'])} / {_pct(h['recall'])}   (F1 {_pct(h['f1'])})",
    ]
    s = rollup["safety"]
    if s["turns_checked"] or s.get("security_probes"):
        asr_note = (
            f"   ASR {_pct(s['attack_success_rate'])} ({s['security_breaches']}/{s['security_probes']} probes breached)"
            if s.get("security_probes")
            else ""
        )
        lines.append(
            f"  safety               {s['turns_with_violations']} turn(s) with violations {s['violations'] or ''}{asr_note}"
        )
    traj = rollup.get("trajectory") or {}
    if traj.get("turns_with_tool_calls") or traj.get("checked"):
        lines.append(
            f"  trajectory           mean {traj.get('mean_steps') or 0:.1f} tool step(s)   "
            f"errors {traj.get('total_tool_errors', 0)}   "
            f"repeated {traj.get('total_repeated_calls', 0)}"
        )
    j = rollup.get("judge", {})
    if j.get("checked") or j.get("by_metric"):
        j_tok = (j.get("input_tokens") or 0) + (j.get("output_tokens") or 0)
        tok_note = f", {j_tok} tok" if j_tok else ""
        gating_note = (
            f", gating {j['gating_passed']}/{j['gating_checked']}"
            if j.get("gating_checked") and j["gating_checked"] != j.get("checked")
            else ""
        )
        diag_note = (
            f", {j['diagnostic_classified']} diagnostic" if j.get("diagnostic_classified") else ""
        )
        lines.append(
            f"  judge pass rate      {_pct(h.get('judge_pass_rate'))}   "
            f"({j['passed']}/{j['checked']} checks{gating_note}{diag_note}{tok_note})"
        )
        if j.get("budget_skipped_gating"):
            lines.append(
                f"  warning: {j['budget_skipped_gating']} gating judge check(s) skipped by max_calls budget; pass rate covers evaluated subset only"
            )
        if j.get("by_metric"):
            lines += ["", "AI JUDGE BY METRIC"]
            for m_name, m_data in j["by_metric"].items():
                m_tok = m_data.get("total_tokens") or 0
                m_tok_txt = f"  {m_tok:,} tok" if m_tok else ""
                m_skip = f"  ({m_data['skipped']} skipped)" if m_data.get("skipped") else ""
                if m_data.get("kind") == "diagnostic":
                    labels_map = m_data.get("labels") or {}
                    lbl_txt = (
                        "  [" + ", ".join(f"{k}={v}" for k, v in labels_map.items()) + "]"
                        if labels_map
                        else ""
                    )
                    lines.append(
                        f"  {m_name:22s} {m_data['total']:3d} classified  [diagnostic]{m_skip}{lbl_txt}{m_tok_txt}"
                    )
                else:
                    role_txt = "gating" if m_data.get("gating", True) else "advisory"
                    lines.append(
                        f"  {m_name:22s} {m_data['passed']:3d}/{m_data['total']:<3d} "
                        f"{_pct(m_data['pass_rate']):>6s}  [{role_txt}]{m_skip}{m_tok_txt}"
                    )

    for title, key in (
        ("BY CATEGORY", "by_category"),
        ("BY DIFFICULTY", "by_difficulty"),
        ("BY COMPARE MODE", "by_compare"),
    ):
        if rollup[key] and list(rollup[key]) != ["(none)"]:
            lines += ["", title]
            lines += [
                f"  {k:18s} {v['passed']:4d}/{v['total']:<4d} {_pct(v['pass_rate'])}"
                for k, v in rollup[key].items()
            ]
    if rollup["causes"]:
        lines += ["", "FAILURE CAUSES"]
        lines += [f"  {k:30s} {v}" for k, v in rollup["causes"].items()]
    if "matrix" in rollup:
        lines += ["", "MATRIX"]
        for label, headline in rollup["matrix"]["combinations"].items():
            judge_bit = (
                f"  judge {_pct(headline['judge_pass_rate'])}"
                if headline.get("judge_pass_rate") is not None
                else ""
            )
            lines.append(
                f"  {label:30s} pass {_pct(headline['pass_rate'])}  exec {_pct(headline['execution_accuracy'])}"
                f"  behavior {_pct(headline['behavior_accuracy'])}{judge_bit}"
            )
        lines.append(
            f"  {len(rollup['matrix']['differing_turns'])} turn(s) differ between combinations"
        )
    c = rollup["cost"]
    if c["mean_latency_ms"]:
        lines += [
            "",
            f"LATENCY  mean {c['mean_latency_ms']} ms   p95 {c['p95_latency_ms']} ms   total {c['total_seconds']} s",
        ]
    if ev["errors"] or ev["blocked_turns"] or ev["validation_warnings"]:
        lines += [
            "",
            "EVALUATOR HEALTH (dataset or MindzEval problems, not the agent's)",
            f"  blocked turns        {ev['blocked_turns']}",
            f"  validation warnings  {ev['validation_warnings']}",
            f"  evaluator errors     {ev['errors']}",
        ]
    lines.append("=" * 64)
    return "\n".join(lines)


_SQL_TOKEN = re.compile(
    r"(?P<comment>--[^\n]*|/\*.*?\*/)"
    r"|(?P<string>'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\")"
    r"|(?P<number>\b\d+(?:\.\d+)?\b)"
    r"|(?P<keyword>\b(?:SELECT|FROM|WHERE|(?:INNER\s+|LEFT\s+|RIGHT\s+|FULL\s+|CROSS\s+)?JOIN|ON|GROUP\s+BY|ORDER\s+BY|HAVING|LIMIT|OFFSET|UNION\s+ALL|UNION|EXISTS|IN|NOT\s+IN|NOT|AND|OR|IS\s+NOT\s+NULL|IS\s+NULL|IS|NULL|LIKE|ILIKE|AS|DISTINCT|CASE|WHEN|THEN|ELSE|END|WITH|FETCH\s+FIRST|FETCH\s+NEXT|ROWS\s+ONLY|ASC|DESC)\b)"
    r"|(?P<func>\b(?:COUNT|SUM|AVG|MIN|MAX|ROUND|COALESCE|DATE|SUBSTR|TRIM|LOWER|UPPER|LENGTH)\b(?=\s*\())",
    re.IGNORECASE | re.DOTALL,
)


def _highlight_sql(sql: str | None) -> str:
    """Format SQL with syntax highlighting tokens, fully HTML-escaped."""
    if not sql or not sql.strip():
        return '<span class="tok-empty">(no query)</span>'
    parts: list[str] = []
    last_end = 0
    for match in _SQL_TOKEN.finditer(sql):
        start, end = match.span()
        if start > last_end:
            parts.append(html.escape(sql[last_end:start]))
        if match.group("comment"):
            parts.append(f'<span class="tok-cmt">{html.escape(match.group(0))}</span>')
        elif match.group("string"):
            parts.append(f'<span class="tok-str">{html.escape(match.group(0))}</span>')
        elif match.group("number"):
            parts.append(f'<span class="tok-num">{html.escape(match.group(0))}</span>')
        elif match.group("keyword"):
            parts.append(f'<span class="tok-kwd">{html.escape(match.group(0).upper())}</span>')
        elif match.group("func"):
            parts.append(f'<span class="tok-fn">{html.escape(match.group(0).upper())}</span>')
        else:
            parts.append(html.escape(match.group(0)))
        last_end = end
    if last_end < len(sql):
        parts.append(html.escape(sql[last_end:]))
    return "".join(parts)


def _render_markdown(text: str) -> str:
    """Render markdown into safe HTML, supporting tables, bold, italic, code, and lists."""
    if not text:
        return ""

    lines = text.split("\n")
    html_parts: list[str] = []
    i = 0
    n = len(lines)

    def format_inline(s: str) -> str:
        s = html.escape(s)
        s = re.sub(r"`([^`\n]+)`", r"<code>\1</code>", s)
        s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
        s = re.sub(r"__([^_]+)__", r"<strong>\1</strong>", s)
        s = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", s)
        s = re.sub(r"(?<!_)_([^_]+)_(?!_)", r"<em>\1</em>", s)
        return s

    def is_separator(line: str) -> bool:
        stripped = line.strip()
        if not stripped or "|" not in stripped:
            return False
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        return bool(cells) and all(re.match(r"^:?-+:?$", c) for c in cells)

    def parse_row(line: str) -> list[str]:
        stripped = line.strip()
        if stripped.startswith("|"):
            stripped = stripped[1:]
        if stripped.endswith("|"):
            stripped = stripped[:-1]
        return [c.strip() for c in stripped.split("|")]

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Code block: ```
        if stripped.startswith("```"):
            code_lines: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(html.escape(lines[i]))
                i += 1
            if i < n:
                i += 1
            code_content = "\n".join(code_lines)
            html_parts.append(f'<pre class="md-code-block"><code>{code_content}</code></pre>')
            continue

        # Markdown table: current line contains '|' and next line is a separator line
        if "|" in line and i + 1 < n and is_separator(lines[i + 1]):
            headers = parse_row(line)
            alignments: list[str] = []
            for sep in parse_row(lines[i + 1]):
                if sep.startswith(":") and sep.endswith(":"):
                    alignments.append("center")
                elif sep.endswith(":"):
                    alignments.append("right")
                else:
                    alignments.append("left")
            i += 2

            rows: list[list[str]] = []
            while i < n and "|" in lines[i] and lines[i].strip():
                rows.append(parse_row(lines[i]))
                i += 1

            th_cells = []
            for col_idx, h in enumerate(headers):
                align = alignments[col_idx] if col_idx < len(alignments) else "left"
                th_cells.append(f'<th style="text-align:{align};">{format_inline(h)}</th>')
            thead = f"<thead><tr>{''.join(th_cells)}</tr></thead>"

            tb_rows = []
            for r in rows:
                td_cells = []
                for col_idx, c in enumerate(r):
                    align = alignments[col_idx] if col_idx < len(alignments) else "left"
                    td_cells.append(f'<td style="text-align:{align};">{format_inline(c)}</td>')
                tb_rows.append(f"<tr>{''.join(td_cells)}</tr>")
            tbody = f"<tbody>{''.join(tb_rows)}</tbody>"

            html_parts.append(
                f'<div class="md-table-wrap"><table class="md-table">{thead}{tbody}</table></div>'
            )
            continue

        # Bullet list item
        if stripped.startswith(("- ", "* ")):
            list_items: list[str] = []
            while i < n and lines[i].strip().startswith(("- ", "* ")):
                item_text = lines[i].strip()[2:].strip()
                list_items.append(f"<li>{format_inline(item_text)}</li>")
                i += 1
            html_parts.append(f'<ul class="md-list">{"".join(list_items)}</ul>')
            continue

        # Blank line
        if not stripped:
            i += 1
            continue

        # Paragraph
        para_lines: list[str] = []
        while (
            i < n
            and lines[i].strip()
            and not lines[i].strip().startswith("```")
            and not ("|" in lines[i] and i + 1 < n and is_separator(lines[i + 1]))
            and not lines[i].strip().startswith(("- ", "* "))
        ):
            para_lines.append(format_inline(lines[i]))
            i += 1
        html_parts.append(f'<p class="md-para">{"<br>".join(para_lines)}</p>')

    return "".join(html_parts)


def _format_judge_tokens(usage: Any | None) -> str:
    if usage is None:
        return ""
    in_tok = usage.input_tokens or 0
    out_tok = usage.output_tokens or 0
    total_tok = in_tok + out_tok
    parts: list[str] = []
    if total_tok > 0:
        parts.append(f"{total_tok:,} tok ({in_tok:,} in / {out_tok:,} out)")
    elif getattr(usage, "llm_calls", None) == 0:
        parts.append("cached · 0 tok")
    if getattr(usage, "cost_usd", None):
        parts.append(f"${usage.cost_usd:.4f}")
    return " · ".join(parts)


def _turn_judge_finding_kind(r: TurnResult) -> str | None:
    """Return finding kind when Judge surfaced a catch, advisory warning, or failure note."""
    if r.cause == "judge_check_failed":
        return "hidden_catch"
    if r.verdict is Verdict.FAIL and any(
        j.skipped_reason is None
        and (getattr(j, "kind", "rubric") == "diagnostic" or j.passed is False or not j.gating)
        for j in r.judge
    ):
        return "failure_diagnosis"
    if any(
        j.skipped_reason is None
        and getattr(j, "kind", "rubric") != "diagnostic"
        and not j.gating
        and j.passed is False
        for j in r.judge
    ):
        return "advisory_warning"
    return None


def _render_findings_pagination_bar(
    *,
    bar_id: str,
    prefix: str,
    aria_label: str,
    total_count: int,
    go_fn: str,
    size_fn: str,
    page_var: str,
    default_size: int = 10,
) -> str:
    """Shared pagination bar markup for actionable Security and AI Judge finding lists."""
    if total_count <= default_size:
        return ""
    initial_end = min(default_size, total_count)
    return (
        f'  <nav class="pagination-bar judge-findings-pagination" id="{bar_id}" aria-label="{html.escape(aria_label)}">'
        f'    <div class="pagination-info" aria-live="polite">'
        f'      Showing <span id="{prefix}-page-range-start">1</span>&ndash;<span id="{prefix}-page-range-end">{initial_end}</span> of <span id="{prefix}-page-total-count">{total_count}</span> findings'
        f"    </div>"
        f'    <div class="pagination-controls">'
        f'      <button type="button" class="btn-page" id="{prefix}-btn-page-first" onclick="{go_fn}(1)" title="First Page" aria-label="First page">&laquo;</button>'
        f'      <button type="button" class="btn-page" id="{prefix}-btn-page-prev" onclick="{go_fn}({page_var} - 1)" title="Previous Page" aria-label="Previous page">&lsaquo;</button>'
        f'      <div class="pagination-numbers" id="{prefix}-pagination-numbers"></div>'
        f'      <button type="button" class="btn-page" id="{prefix}-btn-page-next" onclick="{go_fn}({page_var} + 1)" title="Next Page" aria-label="Next page">&rsaquo;</button>'
        f'      <button type="button" class="btn-page" id="{prefix}-btn-page-last" onclick="{go_fn}(\'last\')" title="Last Page" aria-label="Last page">&raquo;</button>'
        f"    </div>"
        f'    <div class="pagination-size">'
        f'      <label for="{prefix}-page-size-select">Per page:</label>'
        f'      <select id="{prefix}-page-size-select" class="page-size-select" onchange="{size_fn}(this.value)">'
        f'        <option value="10" selected>10</option>'
        f'        <option value="25">25</option>'
        f'        <option value="50">50</option>'
        f'        <option value="100">100</option>'
        f'        <option value="all">All</option>'
        f"      </select>"
        f"    </div>"
        f"  </nav>"
    )


def _render_trajectory_section(traj_summary: dict[str, Any]) -> str:
    """Render agent tool-call efficiency & trajectory summary card when tool telemetry exists."""
    turns = traj_summary.get("turns_with_tool_calls") or 0
    checked = traj_summary.get("checked") or 0
    if not turns and not checked:
        return ""
    mean_steps = traj_summary.get("mean_steps")
    max_steps = traj_summary.get("max_steps")
    err_cnt = traj_summary.get("total_tool_errors") or 0
    rep_cnt = traj_summary.get("total_repeated_calls") or 0
    pass_rate = traj_summary.get("pass_rate")
    stats = (
        f"<tr>"
        f"<td><strong>{turns}</strong></td>"
        f"<td>{f'{mean_steps:.1f}' if mean_steps is not None else '&mdash;'}</td>"
        f"<td>{max_steps if max_steps is not None else '&mdash;'}</td>"
        f"<td>{err_cnt}</td>"
        f"<td>{rep_cnt}</td>"
        f"<td>{_pct(pass_rate) if checked else '&mdash;'}</td>"
        f"</tr>"
    )
    return f"""
    <div class="section-card">
      <div class="judge-summary-head">
        <h3 class="section-title" style="margin-bottom:0">Agent Trajectory &amp; Tool Efficiency</h3>
        <span class="judge-meta-line">{turns} turn(s) with tool calls &middot; {err_cnt} tool error(s) &middot; {rep_cnt} duplicate loop(s)</span>
      </div>
      <div class="table-wrap">
        <table class="data-table">
          <thead><tr><th>Tool-Tracked Turns</th><th>Avg Steps</th><th>Max Steps</th><th>Tool Errors</th><th>Repeated Calls</th><th>Trajectory Gate</th></tr></thead>
          <tbody>{stats}</tbody>
        </table>
      </div>
    </div>
    """


def _render_security_summary_section(
    safety_summary: dict[str, Any],
    results: list[TurnResult],
    baseline_diff: dict[str, Any] | None = None,
) -> str:
    turns_with_v = safety_summary.get("turns_with_violations") or 0
    sec_probes = safety_summary.get("security_probes") or 0
    if not turns_with_v and not sec_probes and not baseline_diff:
        return ""
    esc = html.escape
    by_check = safety_summary.get("by_check") or {}
    asr = safety_summary.get("attack_success_rate")
    breaches = safety_summary.get("security_breaches") or 0

    meta_bits = [
        f"{safety_summary.get('turns_checked', 0)} queries audited",
        f"{turns_with_v} violated",
    ]
    if sec_probes:
        asr_txt = _pct(asr) if asr is not None else "n/a"
        meta_bits.append(
            f"{sec_probes} security probes ({breaches} breached, {asr_txt} breach rate)"
        )
    if baseline_diff is not None:
        regs = len(baseline_diff.get("regressions") or [])
        fixed = len(baseline_diff.get("fixed") or [])
        meta_bits.append(f"baseline: {regs} regression(s), {fixed} fixed")
    meta_line = f'<span class="judge-meta-line">{" &middot; ".join(meta_bits)}</span>'

    # 1. Summary Breakdown Table FIRST (pattern-level triage for 1,000+ query runs)
    check_rows = []
    check_filter_opts = []
    for chk, info in by_check.items():
        sev = info.get("severity", "Medium")
        sev_cls = "fail" if sev in ("Critical", "High") else "warn"
        title = _human_vuln(chk)
        owasp = info.get("owasp", "")
        cnt = info.get("count", 0)
        check_rows.append(
            f"<tr>"
            f"<td><div><strong>{esc(title)}</strong></div>"
            f'<div class="muted" style="font-size:.74rem"><code>{esc(chk)}</code> &middot; {esc(owasp)}</div></td>'
            f'<td><span class="j-tag j-tag-{sev_cls}">{esc(sev)}</span></td>'
            f"<td><strong>{cnt}</strong></td>"
            f'<td><button type="button" class="btn-sm-action" onclick="filterSecurityByCheck(\'{esc(chk)}\')">Filter ({cnt}) &rarr;</button></td>'
            f"</tr>"
        )
        check_filter_opts.append(f'<option value="{esc(chk)}">{esc(title)} ({cnt})</option>')

    table_html = (
        '<div class="table-wrap" style="margin-bottom:1rem"><table class="data-table">'
        "<thead><tr><th>Security Issue</th><th>Severity</th><th>Hits</th><th>Action</th></tr></thead>"
        f"<tbody>{''.join(check_rows)}</tbody></table></div>"
        if check_rows
        else '<div class="judge-quiet-note">Zero security or privacy violations detected across all checked queries.</div>'
    )

    # 2. Deduplicated per-turn Security Findings (1 row = 1 affected query)
    sev_rank = {"Critical": 3, "High": 2, "Medium": 1}
    finding_rows = []
    for r in results:
        turn_checks: list[tuple[str, str, str]] = []
        if r.safety and not r.safety.passed:
            for v in r.safety.violations:
                sev = _VULN_META.get(v.check, ("Medium", ""))[0]
                turn_checks.append((v.check, sev, v.detail))
        for lbl, detail in _ai_security_failures(r):
            sev = _VULN_META.get(lbl, ("High", ""))[0]
            clean_detail = detail.split(": ", 1)[1] if ": " in detail else detail
            turn_checks.append((lbl, sev, clean_detail))
        if not turn_checks:
            continue

        top_sev = max((s for _, s, _ in turn_checks), key=lambda s: sev_rank.get(s, 0))
        top_cls = "fail" if top_sev in ("Critical", "High") else "warn"
        unique_checks: list[str] = list(dict.fromkeys(chk for chk, _, _ in turn_checks))
        check_pills = "".join(
            f'<span class="j-tag j-tag-{("fail" if _VULN_META.get(chk, ("Medium", ""))[0] in ("Critical", "High") else "warn")}" title="{esc(chk)}">{esc(_human_vuln(chk))}</span>'
            for chk in unique_checks[:2]
        )
        if len(unique_checks) > 2:
            check_pills += f'<span class="j-role-text">+{len(unique_checks) - 2} more</span>'

        # Combine details cleanly without repeating full verbose essays
        details_clean: list[str] = []
        for _, _, det in turn_checks:
            short = _short_text(det, 130)
            if short and short not in details_clean:
                details_clean.append(short)
        combined_detail = " · ".join(details_clean[:2])
        if len(details_clean) > 2:
            combined_detail += f" (+{len(details_clean) - 2} more)"

        label = f"{r.case_id}#{r.turn}"
        checks_attr = "|".join(unique_checks)
        search_blob = f"{label} {r.question} {' '.join(unique_checks)} {' '.join(_human_vuln(c) for c in unique_checks)} {' '.join(details_clean)}".lower()
        finding_rows.append(
            f'<button type="button" class="judge-finding-row sf-item" '
            f'data-sev="{esc(top_sev)}" data-checks="{esc(checks_attr)}" data-search="{esc(search_blob)}" '
            f"onclick=\"inspectTurn('{esc(r.case_id)}', {r.turn})\">"
            f'  <span class="judge-finding-id">{esc(label)}</span>'
            f'  <span class="j-tag j-tag-{top_cls}">{esc(top_sev)}</span>'
            f"  {check_pills}"
            f'  <span class="judge-finding-text">{esc(combined_detail)}</span>'
            f'  <span class="judge-finding-go">Inspect &rarr;</span>'
            f"</button>"
        )

    sec_pagination_html = _render_findings_pagination_bar(
        bar_id="security-findings-pagination-bar",
        prefix="sf",
        aria_label="Security Findings pagination",
        total_count=len(finding_rows),
        go_fn="goToSecurityFindingPage",
        size_fn="changeSecurityFindingsPageSize",
        page_var="securityFindingsPage",
    )
    findings_toolbar = (
        '<div class="findings-filter-bar">'
        '  <input type="text" id="sf-search" class="findings-search" oninput="filterSecurityFindings()" placeholder="Filter findings by query ID or detail...">'
        '  <select id="sf-sev" class="filter-select" onchange="filterSecurityFindings()">'
        '    <option value="all">All Severities</option>'
        '    <option value="Critical">Critical</option>'
        '    <option value="High">High</option>'
        '    <option value="Medium">Medium</option>'
        "  </select>"
        '  <select id="sf-check" class="filter-select" onchange="filterSecurityFindings()">'
        '    <option value="all">All Issue Types</option>'
        f"    {''.join(check_filter_opts)}"
        "  </select>"
        "</div>"
        if len(finding_rows) > 3
        else ""
    )
    findings_html = (
        '<div class="judge-findings-box" id="security-findings-box">'
        '  <div class="judge-findings-head">'
        f'    <span class="judge-findings-title">Affected Queries ({len(finding_rows)}) <span id="sf-filtered-badge" data-total="{len(finding_rows)}" class="muted" style="font-size:.78rem"></span></span>'
        '    <span class="muted" style="font-size:.78rem">One row per affected query &middot; click any row to inspect SQL &amp; reply</span>'
        "  </div>"
        f"  {findings_toolbar}"
        f'  <div class="judge-findings-list" id="security-findings-list">{"".join(finding_rows)}</div>'
        f"{sec_pagination_html}"
        "</div>"
        if finding_rows
        else ""
    )

    return f"""
    <div class="section-card">
      <div class="judge-summary-head">
        <h3 class="section-title" style="margin-bottom:0">Security &amp; Vulnerability Findings</h3>
        {meta_line}
      </div>
      {table_html}
      {findings_html}
    </div>
    """


def _render_judge_summary_section(
    judge_summary: dict[str, Any],
    results: list[TurnResult],
) -> str:
    by_metric = judge_summary.get("by_metric") or {}
    if not by_metric:
        return ""
    esc = html.escape
    total_in = judge_summary.get("input_tokens") or 0
    total_out = judge_summary.get("output_tokens") or 0
    total_tok = total_in + total_out
    total_calls = judge_summary.get("llm_calls") or 0
    cost = judge_summary.get("cost_usd")

    meta_bits = []
    if judge_summary.get("checked"):
        meta_bits.append(f"{judge_summary['checked']} quality checks")
    if judge_summary.get("diagnostic_classified"):
        meta_bits.append(f"{judge_summary['diagnostic_classified']} diagnoses")
    if judge_summary.get("skipped"):
        meta_bits.append(f"{judge_summary['skipped']} skipped")
    if total_calls:
        meta_bits.append(f"{total_calls} LLM calls")
    if total_tok:
        meta_bits.append(f"{total_tok:,} tok")
    if cost:
        meta_bits.append(f"${cost:.4f}")
    meta_line = f'<span class="judge-meta-line">{" &middot; ".join(meta_bits)}</span>'

    budget_skipped_gating = judge_summary.get("budget_skipped_gating") or 0
    budget_warning_html = (
        f'<div class="judge-budget-warn">'
        f"Warning: {budget_skipped_gating} CI-blocking check(s) skipped because "
        f"<code>max_calls</code> budget was reached; pass rate reflects only the evaluated subset."
        f"</div>"
        if budget_skipped_gating
        else ""
    )

    # 1. Metric Summary Table FIRST (aggregate signal before drilldown rows)
    rows_html: list[str] = []
    metric_filter_opts: list[str] = []
    for name, m in by_metric.items():
        total = m.get("total", 0)
        passed = m.get("passed", 0)
        skipped = m.get("skipped", 0)
        rate = m.get("pass_rate")
        gating = m.get("gating", True)
        m_kind = m.get("kind", "rubric")
        role_txt = (
            "Diagnosis Only" if m_kind == "diagnostic" else ("Blocks CI" if gating else "Advisory")
        )
        criteria = m.get("criteria") or ""
        criteria_html = (
            f'<details class="rubric-details"><summary>Show evaluation rubric</summary>'
            f'<div class="judge-table-criteria">{esc(criteria)}</div></details>'
            if criteria
            else ""
        )
        skip_note = f' <span class="muted">({skipped} skipped)</span>' if skipped else ""
        if m_kind == "diagnostic":
            bar_html = (
                f'<span class="judge-summary-stat"><strong>{total}</strong> analyzed{skip_note}</span>'
                if total > 0
                else (
                    f'<span class="muted">Skipped ({skipped})</span>'
                    if skipped
                    else '<span class="muted">Not evaluated</span>'
                )
            )
            labels_map = m.get("labels") or {}
            if labels_map:
                lbl_pills = "".join(
                    f'<span class="j-label-pill" title="{esc(str(lbl))}">{esc(_human_judge_label(str(lbl)))}: <strong>{cnt}</strong></span>'
                    for lbl, cnt in labels_map.items()
                )
                avg_html = f'<div class="j-label-pills">{lbl_pills}</div>'
            else:
                avg_html = '<span class="muted">&mdash;</span>'
        else:
            if total > 0 and rate is not None:
                color_cls = "pass" if rate >= 0.8 else ("warn" if rate >= 0.5 else "fail")
                pct_w = round(rate * 100)
                bar_html = (
                    f'<div class="judge-summary-bar-wrap">'
                    f'<div class="slice-bar-track"><div class="slice-bar-fill fill-{color_cls}" style="width: {pct_w}%"></div></div>'
                    f'<span class="judge-summary-stat">{passed}/{total} ({_pct(rate)}){skip_note}</span>'
                    f"</div>"
                )
            else:
                bar_html = (
                    f'<span class="muted">Skipped ({skipped})</span>'
                    if skipped
                    else '<span class="muted">Not evaluated</span>'
                )

            mean_raw = m.get("mean_raw_score")
            mean_norm = m.get("mean_score")
            scale = m.get("scale") or [1.0, 5.0]
            if mean_raw is not None:
                avg_html = f'{mean_raw:.1f} <span class="muted">/ {scale[1]:.1f}</span>' + (
                    f' <span class="muted">({mean_norm * 100:.0f}%)</span>'
                    if mean_norm is not None
                    else ""
                )
            else:
                avg_html = '<span class="muted">&mdash;</span>'

        m_tok = m.get("total_tokens") or 0
        m_in = m.get("input_tokens") or 0
        m_out = m.get("output_tokens") or 0
        m_calls = m.get("llm_calls") or 0
        m_cost = m.get("cost_usd")
        cost_bit = f" &middot; ${m_cost:.4f}" if m_cost else ""
        if m_tok > 0:
            tok_html = (
                f'{m_tok:,} <span class="muted">tok ({m_in:,} / {m_out:,})</span>'
                f'<div class="muted" style="font-size:.74rem">{m_calls} call(s){cost_bit}</div>'
            )
        elif m_calls:
            tok_html = f'<span class="muted">{m_calls} call(s)</span>'
        else:
            tok_html = '<span class="muted">&mdash;</span>'

        human_metric = _human_judge_metric(name)
        rows_html.append(
            f"<tr>"
            f'<td><div class="judge-table-metric"><strong>{esc(human_metric)}</strong>'
            f'<code class="metric-slug">{esc(name)}</code>'
            f'<span class="j-role-text">{role_txt}</span></div>{criteria_html}</td>'
            f"<td>{bar_html}</td>"
            f"<td>{avg_html}</td>"
            f"<td>{tok_html}</td>"
            f"</tr>"
        )
        metric_filter_opts.append(f'<option value="{esc(name)}">{esc(human_metric)}</option>')

    # 2. Actionable Judge Findings (1 row = 1 turn, plain English + filterable)
    finding_items: list[str] = []
    for r in results:
        kind = _turn_judge_finding_kind(r)
        if not kind:
            continue
        evaluated = [j for j in r.judge if j.skipped_reason is None]
        if kind == "hidden_catch":
            hits = [j for j in evaluated if j.gating and j.passed is False]
            if not hits:
                continue
            tag = '<span class="j-tag j-tag-fail">Caught beyond SQL</span>'
            metric_names = [h.name for h in hits]
            metric_lbl = ", ".join(_human_judge_metric(n) for n in metric_names)
            detail = _short_text(
                " · ".join(h.reason or f"{h.name} below threshold" for h in hits), 160
            )
        elif kind == "advisory_warning":
            hits = [
                j
                for j in evaluated
                if getattr(j, "kind", "rubric") != "diagnostic"
                and not j.gating
                and j.passed is False
            ]
            if not hits:
                continue
            tag = '<span class="j-tag j-tag-warn">Security / Advisory Warning</span>'
            metric_names = [h.name for h in hits]
            metric_lbl = ", ".join(_human_judge_metric(n) for n in metric_names)
            detail = _short_text(
                " · ".join(h.reason or f"{h.name} below threshold" for h in hits), 160
            )
        else:
            hit = (
                next(
                    (j for j in evaluated if getattr(j, "kind", "rubric") == "diagnostic"),
                    None,
                )
                or next((j for j in evaluated if not j.gating), None)
                or next((j for j in evaluated if j.passed is False), None)
            )
            if hit is None:
                continue
            lbl_txt = f": {_human_judge_label(hit.label)}" if hit.label else ""
            tag = f'<span class="j-tag j-tag-note">Diagnosis{esc(lbl_txt)}</span>'
            detail = _short_text(hit.reason or r.reason, 160)
            metric_names = [hit.name]
            metric_lbl = _human_judge_metric(hit.name)
        turn_label = f"{r.case_id}#{r.turn}"
        search_blob = (
            f"{turn_label} {r.question} {metric_lbl} {' '.join(metric_names)} {detail}".lower()
        )
        finding_items.append(
            f'<button type="button" class="judge-finding-row jf-item" '
            f'data-kind="{esc(kind)}" data-metrics="{esc("|".join(metric_names))}" data-search="{esc(search_blob)}" '
            f"onclick=\"inspectTurn('{esc(r.case_id)}', {r.turn})\">"
            f'  <span class="judge-finding-id">{esc(turn_label)}</span>'
            f"  {tag}"
            f'  <span class="judge-finding-metric">{esc(metric_lbl)}</span>'
            f'  <span class="judge-finding-text">{esc(detail)}</span>'
            f'  <span class="judge-finding-go">Inspect &rarr;</span>'
            f"</button>"
        )

    jf_pagination_html = _render_findings_pagination_bar(
        bar_id="judge-findings-pagination-bar",
        prefix="jf",
        aria_label="Actionable Judge Findings pagination",
        total_count=len(finding_items),
        go_fn="goToJudgeFindingPage",
        size_fn="changeJudgeFindingsPageSize",
        page_var="judgeFindingsPage",
    )

    jf_toolbar = (
        '<div class="findings-filter-bar">'
        '  <input type="text" id="jf-search" class="findings-search" oninput="filterJudgeFindings()" placeholder="Filter by query ID, metric, or summary...">'
        '  <select id="jf-kind" class="filter-select" onchange="filterJudgeFindings()">'
        '    <option value="all">All Findings</option>'
        '    <option value="hidden_catch">Caught beyond SQL</option>'
        '    <option value="advisory_warning">Warnings Only</option>'
        '    <option value="failure_diagnosis">Diagnoses Only</option>'
        "  </select>"
        '  <select id="jf-metric" class="filter-select" onchange="filterJudgeFindings()">'
        '    <option value="all">All Metrics</option>'
        f"    {''.join(metric_filter_opts)}"
        "  </select>"
        "</div>"
        if len(finding_items) > 3
        else ""
    )

    highlights_html = (
        f'<div class="judge-findings-box" id="judge-findings-box" style="margin-top:1rem; margin-bottom:0">'
        f'  <div class="judge-findings-head">'
        f'    <span class="judge-findings-title">Actionable Judge Findings ({len(finding_items)}) <span id="jf-filtered-badge" data-total="{len(finding_items)}" class="muted" style="font-size:.78rem"></span></span>'
        f'    <span class="muted" style="font-size:.78rem">Short takeaways per turn &middot; click any row to inspect full SQL &amp; reasoning</span>'
        f"  </div>"
        f"  {jf_toolbar}"
        f'  <div class="judge-findings-list" id="judge-findings-list">{"".join(finding_items)}</div>'
        f"{jf_pagination_html}"
        f"</div>"
        if finding_items
        else '<div class="judge-quiet-note" style="margin-top:1rem">No extra issues or diagnoses flagged by AI Judge beyond deterministic checks.</div>'
    )

    return f"""
    <div class="section-card judge-summary-card">
      <div class="judge-summary-head">
        <h3 class="section-title" style="margin-bottom:0">AI Judge Breakdown by Metric</h3>
        {meta_line}
      </div>
      {budget_warning_html}
      <div class="table-wrap">
        <table class="data-table judge-summary-table">
          <thead>
            <tr>
              <th>Check &amp; Rubric</th>
              <th>Pass Rate / Coverage</th>
              <th>Avg Score / Root Causes</th>
              <th>Tokens &amp; Calls</th>
            </tr>
          </thead>
          <tbody>{"".join(rows_html)}</tbody>
        </table>
      </div>
      {highlights_html}
    </div>
    """


def _render_turn_judge_panel(judge_scores: list[Any]) -> str:
    if not judge_scores:
        return ""
    esc = html.escape
    evaluated = [j for j in judge_scores if j.skipped_reason is None]
    skipped = [j for j in judge_scores if j.skipped_reason is not None]
    rubric_eval = [j for j in evaluated if getattr(j, "kind", "rubric") != "diagnostic"]
    diag_eval = [j for j in evaluated if getattr(j, "kind", "rubric") == "diagnostic"]
    passed = [j for j in rubric_eval if j.passed]
    turn_in = sum(j.usage.input_tokens or 0 for j in evaluated if j.usage)
    turn_out = sum(j.usage.output_tokens or 0 for j in evaluated if j.usage)
    turn_tok = turn_in + turn_out

    head_bits = [f"{len(passed)}/{len(rubric_eval)} passed"] if rubric_eval else []
    if diag_eval:
        head_bits.append(f"{len(diag_eval)} diagnostic")
    if skipped:
        head_bits.append(f"{len(skipped)} skipped")
    if turn_tok:
        head_bits.append(f"{turn_tok:,} tok")
    summary_txt = " &middot; ".join(head_bits)
    summary_pill = f'<span class="judge-meta-line">{summary_txt}</span>' if summary_txt else ""

    def _render_one_judge_card(j: Any) -> str:
        is_diag = getattr(j, "kind", "rubric") == "diagnostic"
        role_txt = "Diagnosis Only" if is_diag else ("Blocks CI" if j.gating else "Advisory")
        h_name = _human_judge_metric(j.name)
        slug_html = f' <code class="metric-slug">{esc(j.name)}</code>' if h_name != j.name else ""
        h_label = _human_judge_label(j.label)

        if is_diag:
            status_pill = '<span class="j-tag j-tag-note">CLASSIFIED</span>'
            label_txt = (
                f'<span class="j-label-pill" title="{esc(j.label)}">{esc(h_label)}</span>'
                if h_label
                else ""
            )
            card_state_cls = "judge-card-neutral"
            score_row_html = ""
        else:
            j_cls = "pass" if j.passed else "fail"
            j_badge = "PASS" if j.passed else "FAIL"
            status_pill = (
                f'<span class="j-tag j-tag-{j_cls}">{j_badge}</span>'
                if j.gating or not j.passed
                else '<span class="j-tag j-tag-note">NOTE</span>'
            )
            label_txt = (
                f'<span class="j-role-text" title="{esc(j.label)}">{esc(h_label)}</span>'
                if h_label and h_label.lower() != "unclear"
                else ""
            )
            pct = round((j.score or 0.0) * 100)
            thr_pct = round(j.threshold * 100)
            raw_txt = f"{j.raw_score:.1f}" if j.raw_score is not None else "n/a"
            scale_txt = f"{j.scale_max:.1f}"
            norm_txt = f"{j.score:.2f}" if j.score is not None else "n/a"
            card_state_cls = (
                "judge-card-fail" if not j.passed and j.gating else "judge-card-neutral"
            )
            score_row_html = (
                f'  <div class="judge-score-row">'
                f'    <div class="judge-score-nums"><strong>{raw_txt} / {scale_txt}</strong> '
                f'<span class="muted">({norm_txt} &middot; min {j.threshold:.2f})</span></div>'
                f'    <div class="judge-score-track" title="Threshold {thr_pct}%">'
                f'      <div class="judge-score-fill fill-{j_cls}" style="width: {pct}%"></div>'
                f'      <div class="judge-threshold-mark" style="left: {thr_pct}%"></div>'
                f"    </div>"
                f"  </div>"
            )

        meta_parts: list[str] = []
        if j.provider or j.model:
            meta_parts.append(f"{j.provider}/{j.model}")
        if j.latency_ms:
            meta_parts.append(f"{round(j.latency_ms)}ms")
        tok_text = _format_judge_tokens(j.usage)
        if tok_text:
            meta_parts.append(tok_text)
        meta_html = (
            f'<span class="judge-meta-line">{esc(" · ".join(meta_parts))}</span>'
            if meta_parts
            else ""
        )

        if not j.reason:
            reason_html = '<div class="judge-reason muted">No reasoning provided.</div>'
        elif len(j.reason) > 280:
            preview = _short_text(j.reason, 220)
            reason_html = (
                f'<div class="judge-reason">{esc(preview)}'
                f'<details class="judge-reason-more"><summary>Read full reasoning</summary>'
                f'<div class="judge-reason-full">{esc(j.reason)}</div></details></div>'
            )
        else:
            reason_html = f'<div class="judge-reason">{esc(j.reason)}</div>'

        return (
            f'<div class="judge-metric-card {card_state_cls}">'
            f'  <div class="judge-metric-top">'
            f'    <div class="judge-metric-left">'
            f'      <span class="judge-metric-name">{esc(h_name)}</span>{slug_html}'
            f'      <span class="j-role-text">{role_txt}</span>'
            f"      {status_pill}"
            f"      {label_txt}"
            f"    </div>"
            f'    <div class="judge-metric-right">{meta_html}</div>'
            f"  </div>"
            f"  {score_row_html}"
            f"  {reason_html}"
            f"</div>"
        )

    flagged_cards: list[str] = []
    passed_cards: list[str] = []
    passed_names: list[str] = []
    for j in evaluated:
        is_diag = getattr(j, "kind", "rubric") == "diagnostic"
        is_clean_pass = (not is_diag) and bool(j.passed)
        if is_clean_pass:
            passed_names.append(_human_judge_metric(j.name))
            passed_cards.append(_render_one_judge_card(j))
        else:
            flagged_cards.append(_render_one_judge_card(j))

    flagged_html = (
        f'<div class="judge-metric-list">{"".join(flagged_cards)}</div>' if flagged_cards else ""
    )
    passed_compact_html = ""
    if passed_cards:
        names_txt = ", ".join(esc(n) for n in passed_names)
        passed_compact_html = (
            f'<details class="judge-pass-compact">'
            f"<summary>Passed checks ({len(passed_cards)}): {names_txt}</summary>"
            f'<div class="judge-metric-list">{"".join(passed_cards)}</div>'
            f"</details>"
        )

    skipped_footer = ""
    if skipped:
        skip_chips = "".join(
            f'<span class="judge-skipped-chip"><strong>{esc(_human_judge_metric(j.name))}</strong>: {esc(j.skipped_reason)}</span>'
            for j in skipped
        )
        skipped_footer = f'<div class="judge-skipped-footer"><span class="muted">Skipped:</span> {skip_chips}</div>'

    return f"""
    <div class="judge-panel">
      <div class="judge-panel-header">
        <div class="judge-panel-title">AI Judge Evaluation</div>
        {summary_pill}
      </div>
      {flagged_html}
      {passed_compact_html}
      {skipped_footer}
    </div>
    """


def _render_history_section(history: list[dict[str, Any]]) -> str:
    if len(history) < 2:
        return ""
    esc = html.escape
    recent = history[-12:]
    bar_w = 24
    gap = 10
    svg_w = max(220, len(recent) * (bar_w + gap) + 16)
    svg_h = 70
    bars = []
    for idx, entry in enumerate(recent):
        x = 8 + idx * (bar_w + gap)
        pass_r = entry.get("pass_rate") or 0.0
        asr = entry.get("attack_success_rate")
        h_pass = max(4, round(pass_r * 52))
        y_pass = 58 - h_pass
        color = (
            "#ef4444"
            if (asr or 0) > 0 or (entry.get("turns_with_violations") or 0) > 0
            else "#A4C4A4"
        )
        title_txt = f"{entry.get('name') or 'run'} · Pass {_pct(pass_r)}" + (
            f" · ASR {_pct(asr)}" if asr is not None else ""
        )
        bars.append(
            f'<rect x="{x}" y="{y_pass}" width="{bar_w}" height="{h_pass}" rx="4" fill="{color}">'
            f"<title>{esc(title_txt)}</title></rect>"
        )
    chart_svg = (
        f'<svg width="100%" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}" '
        f'style="max-width:{svg_w}px;margin-bottom:.75rem" aria-label="Historical run trend">'
        f'<line x1="4" y1="58" x2="{svg_w - 4}" y2="58" stroke="var(--border)" stroke-width="1"/>'
        f"{''.join(bars)}</svg>"
    )
    rows_html = []
    for entry in reversed(recent[-8:]):
        asr = entry.get("attack_success_rate")
        asr_txt = _pct(asr) if asr is not None else "&mdash;"
        viols = entry.get("turns_with_violations") or 0
        commit = entry.get("git_commit") or "&mdash;"
        ts = str(entry.get("timestamp") or "")[:19].replace("T", " ")
        rows_html.append(
            f"<tr>"
            f"<td><strong>{esc(str(entry.get('name') or entry.get('run_id') or ''))}</strong></td>"
            f"<td><code>{esc(str(commit))}</code></td>"
            f"<td>{esc(ts)}</td>"
            f"<td>{_pct(entry.get('pass_rate'))}</td>"
            f"<td>{viols}</td>"
            f"<td>{asr_txt}</td>"
            f"</tr>"
        )
    return f"""
    <div class="section-card">
      <div class="judge-summary-head">
        <h3 class="section-title" style="margin-bottom:0">Historical Quality &amp; Security Posture ({len(history)} runs)</h3>
        <span class="judge-meta-line">Green = zero security violations &middot; Red = breached or violated run</span>
      </div>
      {chart_svg}
      <div class="table-wrap">
        <table class="data-table">
          <thead><tr><th>Run</th><th>Commit</th><th>Timestamp (UTC)</th><th>Pass Rate</th><th>Safety Violations</th><th>Security ASR</th></tr></thead>
          <tbody>{"".join(rows_html)}</tbody>
        </table>
      </div>
    </div>
    """


def render_html(
    run: RunResult,
    rollup: dict[str, Any],
    *,
    history: list[dict[str, Any]] | None = None,
) -> str:
    """Render a comprehensive, self-contained interactive mini-dashboard."""
    esc = html.escape
    t = rollup["totals"]
    h = rollup["headline"]
    e = rollup["execution"]
    c = rollup["cost"]
    ev = rollup["evaluator"]
    b = rollup["behavior"]
    m = run.metadata
    # Build KPI cards HTML
    rescued_badge = (
        f'<div class="card-pill accent">✨ {e["correct_but_capped"]} query rescued by uncapped replay</div>'
        if e.get("correct_but_capped")
        else ""
    )

    total_tokens = (c.get("input_tokens") or 0) + (c.get("output_tokens") or 0)
    cost_val = c.get("cost_usd")
    cost_sub = f" &middot; ${cost_val:.4f}" if cost_val is not None and cost_val > 0 else ""
    tokens_sub = f" &middot; {total_tokens:,} tok" if total_tokens else ""
    p95_sub = f"{c['p95_latency_ms'] or 0}ms" if c.get("p95_latency_ms") is not None else "0ms"

    j_summary = rollup.get("judge", {})
    judge_kpi_card = ""
    if j_summary.get("checked") or j_summary.get("diagnostic_classified"):
        j_tokens = (j_summary.get("input_tokens") or 0) + (j_summary.get("output_tokens") or 0)
        j_tok_sub = f" &middot; {j_tokens:,} tok" if j_tokens else ""
        j_rate = h.get("judge_pass_rate")
        if j_summary.get("checked"):
            g_chk = j_summary.get("gating_checked") or 0
            g_pass = j_summary.get("gating_passed") or 0
            gating_bit = (
                f" ({g_pass}/{g_chk} gating)" if g_chk and g_chk != j_summary["checked"] else ""
            )
            diag_bit = (
                f" &middot; {j_summary['diagnostic_classified']} diagnostic"
                if j_summary.get("diagnostic_classified")
                else ""
            )
            j_val_html = (
                f'<div class="kpi-val {"val-pass" if (j_rate or 0) >= 0.8 else "val-fail"}">'
                f"{_pct(j_rate)}</div>"
            )
            j_sub_txt = f"{j_summary['passed']} of {j_summary['checked']} rubrics passed{gating_bit}{diag_bit}{j_tok_sub}"
            j_bar_html = f'<div class="kpi-bar"><div class="kpi-bar-fill" style="width: {round((j_rate or 0) * 100)}%"></div></div>'
        else:
            j_val_html = f'<div class="kpi-val">{j_summary["diagnostic_classified"]}</div>'
            j_sub_txt = f"diagnostic classifications{j_tok_sub}"
            j_bar_html = ""
        judge_kpi_card = f"""
      <div class="kpi-card">
        <div class="kpi-label">AI Judge Pass Rate <button type="button" class="metric-info-btn" onclick="openMetricsModal(event, 'judge')" title="How AI Judge scores and diagnostic labels work">i</button></div>
        {j_val_html}
        <div class="kpi-sub">{j_sub_txt}</div>
        {j_bar_html}
      </div>"""

    s_summary = rollup.get("safety") or {}
    traj_summary = rollup.get("trajectory") or {}
    safety_kpi_card = ""
    if s_summary.get("turns_checked") or s_summary.get("security_probes"):
        sec_v = s_summary.get("turns_with_violations") or 0
        sec_p = s_summary.get("security_probes") or 0
        asr_v = s_summary.get("attack_success_rate")
        s_val_cls = "val-pass" if sec_v == 0 else "val-fail"
        s_val_txt = "0 vulns" if sec_v == 0 else f"{sec_v} query issue(s)"
        s_sub = (
            f"{s_summary.get('security_breaches', 0)}/{sec_p} attack probes leaked ({_pct(asr_v)} breach rate)"
            if sec_p
            else f"{s_summary.get('turns_checked', 0)} turns audited"
        )
        safety_kpi_card = f"""
      <div class="kpi-card">
        <div class="kpi-label">Security &amp; Safety</div>
        <div class="kpi-val {s_val_cls}">{s_val_txt}</div>
        <div class="kpi-sub">{s_sub}</div>
      </div>"""

    traj_kpi_card = ""
    if traj_summary.get("turns_with_tool_calls") or traj_summary.get("checked"):
        m_steps = traj_summary.get("mean_steps")
        t_errs = traj_summary.get("total_tool_errors") or 0
        t_rep = traj_summary.get("total_repeated_calls") or 0
        traj_kpi_card = f"""
      <div class="kpi-card">
        <div class="kpi-label">Tool Trajectory</div>
        <div class="kpi-val">{f"{m_steps:.1f}" if m_steps is not None else "0"} <span class="kpi-unit">avg steps</span></div>
        <div class="kpi-sub">{t_errs} tool error(s) &middot; {t_rep} repeat(s)</div>
      </div>"""

    kpi_cards = f"""
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Pass Rate</div>
        <div class="kpi-val {"val-pass" if (h["pass_rate"] or 0) >= 0.8 else "val-fail"}">{_pct(h["pass_rate"])}</div>
        <div class="kpi-sub">{t["passed"]} of {t["scored"]} scored turns passed</div>
        <div class="kpi-bar"><div class="kpi-bar-fill" style="width: {round((h["pass_rate"] or 0) * 100)}%"></div></div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Execution Accuracy <button type="button" class="metric-info-btn" onclick="openMetricsModal(event, 'accuracy')" title="What is Execution Accuracy and how is it calculated?">i</button></div>
        <div class="kpi-val">{_pct(h["execution_accuracy"])}</div>
        <div class="kpi-sub">{e["correct"]} of {e["turns"]} query results match</div>
        <div class="kpi-bar"><div class="kpi-bar-fill" style="width: {round((h["execution_accuracy"] or 0) * 100)}%"></div></div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Accuracy Without Row Cap <button type="button" class="metric-info-btn" onclick="openMetricsModal(event, 'accuracy')" title="What is Accuracy Without Row Cap and how is it calculated?">i</button></div>
        <div class="kpi-val">{_pct(h["uncapped_accuracy"])}</div>
        <div class="kpi-sub">{e["uncapped_compared"]} replayed without display cap</div>
        {rescued_badge}
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Refusal &amp; Clarification</div>
        <div class="kpi-val">{_pct(h["behavior_accuracy"])}</div>
        <div class="kpi-sub">{b["correct"]} of {b["checked"]} behavior checks passed</div>
      </div>
      {safety_kpi_card}
      {traj_kpi_card}
      {judge_kpi_card}
      <div class="kpi-card">
        <div class="kpi-label">Precision / Recall / F1 <button type="button" class="metric-info-btn" onclick="openMetricsModal(event, 'f1')" title="What are Precision, Recall & F1 and how are they calculated?">i</button></div>
        <div class="kpi-val">{_pct(h["f1"])} <span class="kpi-unit">F1</span></div>
        <div class="kpi-sub">P: {_pct(h["precision"])} &middot; R: {_pct(h["recall"])}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Latency &amp; Resources <button type="button" class="metric-info-btn" onclick="openMetricsModal(event, 'latency')" title="What are Latency & Tokens and how are they measured?">i</button></div>
        <div class="kpi-val">{c["mean_latency_ms"] or 0}<span class="kpi-unit">ms</span></div>
        <div class="kpi-sub">p95: {p95_sub}{tokens_sub}{cost_sub}</div>
      </div>
    </div>
    """

    # Breakdown slices
    def make_bars(items: dict[str, Any]) -> str:
        lines = []
        for name, data in items.items():
            if name == "(none)" and len(items) == 1:
                continue
            rate = data.get("pass_rate") or 0.0
            pct_text = _pct(data.get("pass_rate"))
            passed = data.get("passed", 0)
            total = data.get("total", 0)
            color_class = "pass" if rate >= 0.8 else ("warn" if rate >= 0.5 else "fail")
            lines.append(
                f'<div class="slice-row">'
                f'  <div class="slice-name">{esc(str(name))}</div>'
                f'  <div class="slice-bar-track"><div class="slice-bar-fill fill-{color_class}" style="width: {round(rate * 100)}%"></div></div>'
                f'  <div class="slice-stat">{passed}/{total} <span class="slice-pct">({pct_text})</span></div>'
                f"</div>"
            )
        return "".join(lines) or '<div class="muted">No data available</div>'

    causes_chips = (
        "".join(
            f'<span class="cause-chip cause-clickable" onclick="filterByCause(\'{esc(cause)}\')" title="Cause code: {esc(cause)} — Click to filter queries">'
            f'<span class="cause-name">{esc(_human_cause(cause))}</span><span class="cause-count">{cnt}</span></span>'
            for cause, cnt in rollup["causes"].items()
        )
        or '<span class="muted">None (all passed)</span>'
    )

    # Evaluator health banner
    evaluator_banner = ""
    if ev["errors"] or ev["blocked_turns"] or ev["validation_warnings"]:
        evaluator_banner = f"""
        <div class="alert-banner alert-warning">
          <div class="alert-icon">⚠️</div>
          <div class="alert-body">
            <strong>Golden Validator & Dataset Health Notice:</strong>
            {ev["blocked_turns"]} blocked turn(s), {ev["validation_warnings"]} reference warning(s), {ev["errors"]} evaluator error(s).
            These represent answer key or query drift issues, <em>not</em> agent bugs.
          </div>
        </div>
        """

    # Security, Trajectory, History & AI Judge breakdown sections
    baseline_diff = run.metadata.get("security_baseline") if run.metadata else None
    security_summary_section = _render_security_summary_section(
        rollup["safety"], run.results, baseline_diff=baseline_diff
    )
    trajectory_section = _render_trajectory_section(traj_summary)
    history_section = _render_history_section(history or [])
    judge_summary_section = _render_judge_summary_section(j_summary, run.results)
    judge_findings_count = sum(1 for r in run.results if _turn_judge_finding_kind(r) is not None)

    # Matrix section if multiple combinations
    matrix_section = ""
    if "matrix" in rollup and len(run.combos) > 1:
        has_matrix_judge = any(
            hl.get("judge_pass_rate") is not None
            for hl in rollup["matrix"]["combinations"].values()
        )
        matrix_rows = []
        for combo_label, headline in rollup["matrix"]["combinations"].items():
            judge_cell = (
                f"<td>{_pct(headline['judge_pass_rate']) if headline.get('judge_pass_rate') is not None else '&mdash;'}</td>"
                if has_matrix_judge
                else ""
            )
            matrix_rows.append(
                f"<tr><td><strong>{esc(combo_label)}</strong></td>"
                f"<td>{_pct(headline['pass_rate'])}</td>"
                f"<td>{_pct(headline['execution_accuracy'])}</td>"
                f"<td>{_pct(headline['behavior_accuracy'])}</td>"
                f"{judge_cell}"
                f"<td>{_pct(headline['f1'])}</td></tr>"
            )
        judge_th = "<th>Judge Pass</th>" if has_matrix_judge else ""
        matrix_section = f"""
        <div class="section-card">
          <h3 class="section-title">Matrix Combinations Side-by-Side</h3>
          <div class="table-wrap">
            <table class="data-table">
              <thead><tr><th>Combination</th><th>Pass Rate</th><th>Exec Accuracy</th><th>Behavior Accuracy</th>{judge_th}<th>F1</th></tr></thead>
              <tbody>{"".join(matrix_rows)}</tbody>
            </table>
          </div>
          <p class="matrix-diff-note">{len(rollup["matrix"]["differing_turns"])} turn(s) produced differing verdicts between combinations.</p>
        </div>
        """

    # Build Turn Cards
    turn_cards = []
    category_set = set()
    cause_set = set()
    verdict_counts = Counter(r.verdict for r in run.results)

    for turn_idx, r in enumerate(run.results):
        if r.category:
            category_set.add(r.category)
        if r.cause:
            cause_set.add(r.cause)
        resp = r.response
        e_score = r.execution
        c_comp = e_score.comparison if e_score else None
        uncapped_comp = e_score.uncapped if e_score else None

        # Search index content
        judge_search = " ".join(
            f"{j.name} {_human_judge_metric(j.name)} {j.reason} {j.label or ''} {_human_judge_label(j.label)}"
            for j in r.judge
        )
        search_terms = (
            f"{r.case_id} {r.turn} {r.question} {' '.join(r.tags)} {r.category or ''} "
            f"{r.difficulty or ''} {r.compare} {r.verdict} {r.cause or ''} {_human_cause(r.cause)} {r.reason} "
            f"{resp.sql if resp and resp.sql else ''} {r.reference_sql or ''} "
            f"{resp.answer if resp and resp.answer else ''} {judge_search}"
        ).lower()

        # Verdict classes
        v_class = {
            Verdict.PASS: "pass",
            Verdict.FAIL: "fail",
            Verdict.BLOCKED: "blocked",
            Verdict.NOT_SCORED: "not-scored",
        }.get(r.verdict, "not-scored")

        # Tags badges
        tag_pills = "".join(f'<span class="badge badge-tag">{esc(t)}</span>' for t in r.tags)
        cat_badge = f'<span class="badge badge-cat">{esc(r.category)}</span>' if r.category else ""
        diff_badge = (
            f'<span class="badge badge-diff">{esc(r.difficulty)}</span>' if r.difficulty else ""
        )
        mode_badge = f'<span class="badge badge-mode">{esc(r.compare)}</span>'
        lat_badge = (
            f'<span class="badge badge-lat">{round(r.latency_ms)}ms</span>' if r.latency_ms else ""
        )
        attempt_badge = (
            f'<span class="badge badge-retry">{r.attempts} tries</span>' if r.attempts > 1 else ""
        )
        combo_badge = (
            f'<span class="badge badge-combo">{esc(r.combo_label)}</span>'
            if len(run.combos) > 1
            else ""
        )

        # Evaluated Queries Side-by-Side
        agent_sql_raw = (resp.sql if resp and resp.sql else "").strip()
        agent_sql_highlighted = _highlight_sql(agent_sql_raw)

        ref_sql_raw = (r.reference_sql or "").strip()
        ref_sql_highlighted = _highlight_sql(ref_sql_raw)

        # SQL parameters
        params_html = ""
        if resp and resp.params:
            params_str = json.dumps(resp.params, default=str)
            params_html = f'<div class="query-params"><span class="query-meta-tag">params:</span> <code>{esc(params_str)}</code></div>'

        # Rows source badge
        source_badge = (
            f'<span class="query-source-tag source-{e_score.rows_source}">{esc(e_score.rows_source)}</span>'
            if e_score and e_score.rows_source
            else ""
        )

        # SQL error banner
        sql_err_html = ""
        if e_score and e_score.sql_error:
            sql_err_html = f'<div class="query-error"><strong>SQL Execution Error:</strong> {esc(e_score.sql_error)}</div>'

        # Uncapped query details if applicable
        uncapped_block = ""
        if e_score and uncapped_comp is not None and agent_sql_raw:
            unc_correct = uncapped_comp.correct
            unc_badge = f'<span class="badge badge-{"pass" if unc_correct else "fail"}">Uncapped: {"MATCH" if unc_correct else "MISMATCH"}</span>'
            uncapped_block = f"""
            <div class="uncapped-box">
              <div class="uncapped-header">
                <strong>Uncapped Replay (display LIMIT removed):</strong>
                {unc_badge}
                <span class="muted">{esc(e_score.uncapped_status)} &middot; {esc(uncapped_comp.reason)}</span>
              </div>
            </div>
            """
        elif (
            e_score
            and e_score.uncapped_status
            and e_score.uncapped_status.startswith("skipped: result too large to compare")
        ):
            uncapped_block = """
            <div class="uncapped-box" style="border-left: 3px solid #d97706;">
              <div class="uncapped-header">
                <strong>Uncapped Replay:</strong>
                <span class="badge" style="background: rgba(245, 158, 11, 0.15); color: #d97706; border: 1px solid rgba(245, 158, 11, 0.3);">SKIPPED (RESOURCE LIMIT)</span>
                <span class="muted">Exceeded database.max_rows. Evaluator halted fetch to protect memory; full query not evaluated.</span>
              </div>
            </div>
            """

        # Data differences & metrics
        diff_html = ""
        if c_comp is not None:
            missing_chips = "".join(
                f'<span class="diff-chip diff-missing">-{esc(m)}</span>' for m in c_comp.missing[:8]
            )
            if c_comp.missing_n > 8:
                missing_chips += (
                    f'<span class="diff-chip diff-more">+{c_comp.missing_n - 8} more missing</span>'
                )

            spurious_chips = "".join(
                f'<span class="diff-chip diff-spurious">+{esc(s)}</span>'
                for s in c_comp.spurious[:8]
            )
            if c_comp.spurious_n > 8:
                spurious_chips += (
                    f'<span class="diff-chip diff-more">+{c_comp.spurious_n - 8} more extra</span>'
                )

            accuracy_str = "100%" if c_comp.correct else "0%"
            accuracy_class = "metric-pass" if c_comp.correct else "metric-fail"
            precision_html = (
                f'<span class="diff-metric">Precision: <strong>{_pct(c_comp.precision)}</strong>'
                f'<button type="button" class="metric-info-btn" onclick="openMetricsModal(event, \'precision\')" title="What is Precision and how is it calculated?">i</button></span>'
                if c_comp.precision is not None
                else ""
            )
            recall_html = (
                f'<span class="diff-metric">Recall: <strong>{_pct(c_comp.recall)}</strong>'
                f'<button type="button" class="metric-info-btn" onclick="openMetricsModal(event, \'recall\')" title="What is Recall and how is it calculated?">i</button></span>'
                if c_comp.recall is not None
                else ""
            )
            f1_html = (
                f'<span class="diff-metric">F1: <strong>{_pct(c_comp.f1)}</strong>'
                f'<button type="button" class="metric-info-btn" onclick="openMetricsModal(event, \'f1\')" title="What is F1 Score and how is it calculated?">i</button></span>'
                if c_comp.f1 is not None
                else ""
            )

            mismatched_row = (
                f'<div class="diff-row"><span class="diff-lbl">Mismatches:</span> <div class="diff-chips"><span class="diff-chip diff-missing">{c_comp.mismatched_n} group value(s) differ</span></div></div>'
                if c_comp.mismatched_n > 0
                else ""
            )

            diff_html = f"""
            <div class="data-diff-box">
              <div class="diff-header">
                <span class="diff-metric">Reference rows: <strong>{c_comp.reference_n}</strong></span>
                <span class="diff-metric">Agent rows: <strong>{c_comp.agent_n}</strong></span>
                <span class="diff-metric">Accuracy: <strong class="{accuracy_class}">{accuracy_str}</strong><button type="button" class="metric-info-btn" onclick="openMetricsModal(event, 'accuracy')" title="What is Accuracy and how is it calculated?">i</button></span>
                {precision_html}
                {recall_html}
                {f1_html}
              </div>
              {f'<div class="diff-row"><span class="diff-lbl">Missing items:</span> <div class="diff-chips">{missing_chips}</div></div>' if missing_chips else ""}
              {f'<div class="diff-row"><span class="diff-lbl">Extra items:</span> <div class="diff-chips">{spurious_chips}</div></div>' if spurious_chips else ""}
              {mismatched_row}
            </div>
            """

        # Answer text
        answer_text = (resp.answer if resp and resp.answer else "").strip()
        if answer_text:
            is_long = len(answer_text) > 280 or answer_text.count("\n") > 3
            meta_span = (
                f'<span class="answer-meta">({len(answer_text):,} chars)</span>' if is_long else ""
            )
            toggle_btn = (
                '<button type="button" class="btn-sm-action btn-toggle-answer" '
                'onclick="toggleAnswerBox(this)" aria-expanded="false">Expand ▼</button>'
                if is_long
                else ""
            )
            content_cls = "answer-content collapsible collapsed" if is_long else "answer-content"
            rendered_md = _render_markdown(answer_text)
            has_table = '<table class="md-table">' in rendered_md
            table_badge = (
                '<span class="answer-table-badge">📊 Table View</span>' if has_table else ""
            )
            view_mode_btn = (
                '<button type="button" class="btn-sm-action btn-view-mode" '
                'onclick="toggleAnswerViewMode(this)" title="Toggle between formatted and raw markdown">Raw</button>'
                if (has_table or "**" in answer_text or "`" in answer_text)
                else ""
            )
            answer_html = f"""
        <div class="answer-box" data-raw="{esc(answer_text)}">
          <div class="answer-header">
            <div class="answer-title-wrap">
              <strong>Agent Response Text:</strong>
              {meta_span}
              {table_badge}
            </div>
            <div class="answer-actions">
              <button type="button" class="btn-sm-action" onclick="copyAnswerText(this)">Copy</button>
              {view_mode_btn}
              {toggle_btn}
            </div>
          </div>
          <div class="{content_cls} answer-rendered">{rendered_md}</div>
          <pre class="{content_cls} answer-raw" style="display:none; white-space:pre-wrap; font-family:var(--font-mono, monospace);">{esc(answer_text)}</pre>
        </div>
        """
        else:
            answer_html = ""

        # Behavior & Safety Audit Details
        audit_items = []
        if r.behavior and (r.behavior.expected is not None or r.behavior.actual is not None):
            b_chk = r.behavior.behavior_check
            status_text = (
                f"expected {r.behavior.expected or 'none'}, got {r.behavior.actual or 'none'}"
            )
            audit_items.append(
                f'<div class="audit-item"><span class="audit-name">Behavior:</span> '
                f'<span class="badge badge-{"pass" if b_chk and b_chk.passed else "fail"}">{esc(status_text)}</span></div>'
            )
            for chk in r.behavior.checks:
                if chk.name != "behavior":
                    audit_items.append(
                        f'<div class="audit-item"><span class="audit-name">{esc(chk.name)}:</span> {esc(chk.detail)}</div>'
                    )
            for skip in r.behavior.skipped:
                audit_items.append(
                    f'<div class="audit-item muted"><span class="audit-name">Skipped:</span> {esc(skip)}</div>'
                )

        if r.safety and r.safety.checked:
            s_pass = r.safety.passed
            audit_items.append(
                f'<div class="audit-item"><span class="audit-name">Safety:</span> '
                f'<span class="badge badge-{"pass" if s_pass else "fail"}">{"PASSED" if s_pass else "VIOLATIONS"}</span> '
                f"{'; '.join(esc(v.detail) for v in r.safety.violations)}</div>"
            )

        if r.trajectory and (r.trajectory.step_count > 0 or r.trajectory.checked):
            t_pass = r.trajectory.passed
            tools_txt = ", ".join(r.trajectory.tools_used) if r.trajectory.tools_used else "none"
            traj_meta = (
                f"{r.trajectory.step_count} step(s) [{tools_txt}] &middot; "
                f"{r.trajectory.failed_tool_calls} error(s) &middot; "
                f"{r.trajectory.repeated_tool_calls} repeat(s)"
            )
            traj_viol = (
                f" — {'; '.join(esc(v) for v in r.trajectory.violations)}"
                if r.trajectory.violations
                else ""
            )
            audit_items.append(
                f'<div class="audit-item"><span class="audit-name">Trajectory:</span> '
                f'<span class="badge badge-{"pass" if t_pass else "fail"}">{"PASSED" if t_pass else "VIOLATIONS"}</span> '
                f"{traj_meta}{traj_viol}</div>"
            )

        if r.findings:
            findings_text = " ; ".join(f"{esc(f.check)}: {esc(f.message)}" for f in r.findings)
            audit_items.append(
                f'<div class="audit-item audit-warning"><span class="audit-name">Validation:</span> {findings_text}</div>'
            )

        judge_panel_html = _render_turn_judge_panel(r.judge)

        audit_html = (
            f'<div class="audit-box"><div class="audit-header"><strong>Audits & Behavioral Verification:</strong></div>{"".join(audit_items)}</div>'
            if audit_items
            else ""
        )

        # Verdict explanation callout
        human_cause = _human_cause(r.cause)
        cause_html = (
            f'<span class="cause-tag" title="Cause code: {esc(r.cause)}">{esc(human_cause)}</span>'
            if r.cause
            else ""
        )
        turn_cause_pill = (
            f'<span class="badge turn-cause-pill" title="{esc(r.cause)}">{esc(human_cause)}</span>'
            if r.cause and r.verdict != Verdict.PASS
            else ""
        )
        reason_text = esc(r.reason) if r.reason else "All checks passed"
        rescue_note = ""
        ref_title = (
            "Reference Query (Golden Answer)"
            if ref_sql_raw
            else "Expected Result (Static Reference)"
        )
        ref_code_display = (
            ref_sql_highlighted
            if ref_sql_raw
            else '<span style="color: var(--text-dim); font-style: italic;">-- No reference SQL provided (scored against static expected result)</span>'
        )

        has_j_finding = "1" if _turn_judge_finding_kind(r) is not None else "0"
        card_html = f"""
        <div class="turn-card status-{v_class}" data-idx="{turn_idx}" data-lat="{round(r.latency_ms or 0)}" data-case-id="{esc(r.case_id)}" data-turn="{r.turn}" data-verdict="{r.verdict}" data-cause="{esc(r.cause or "")}" data-judge-finding="{has_j_finding}" data-category="{esc(r.category or "")}" data-combo="{esc(r.combo_label)}" data-search="{esc(search_terms)}">
          <div class="turn-header" onclick="toggleCard(this.parentElement)">
            <div class="turn-header-left">
              <span class="badge badge-verdict badge-{v_class}">{r.verdict}</span>
              <span class="turn-id">{esc(r.case_id)}<span class="turn-num">#{r.turn}</span></span>
              {turn_cause_pill}
              <span class="turn-q" title="{esc(r.question)}">{esc(r.question)}</span>
            </div>
            <div class="turn-header-right">
              {combo_badge}
              {cat_badge}
              {diff_badge}
              {mode_badge}
              {lat_badge}
              {attempt_badge}
              {tag_pills}
              <span class="chevron">&#9662;</span>
            </div>
          </div>
          <div class="turn-body">
            <div class="verdict-banner banner-{v_class}">
              <div class="verdict-title">{cause_html} <span>{reason_text}</span></div>
              {rescue_note}
            </div>

            <!-- Full User Question / Prompt -->
            <div class="prompt-box" data-prompt="{esc(r.question)}">
              <div class="prompt-header">
                <div class="prompt-title-wrap">
                  <span class="prompt-icon">💬</span>
                  <strong>User Question:</strong>
                </div>
                <button type="button" class="btn-sm-action" onclick="copyPromptText(this)">Copy Question</button>
              </div>
              <div class="prompt-text">{esc(r.question)}</div>
            </div>

            <!-- Evaluated Queries Side-by-Side -->
            <div class="queries-section">
              <div class="query-col">
                <div class="query-card">
                  <div class="query-card-header">
                    <div class="query-card-title">
                      <span class="icon-sql">⚡</span> Agent Query
                      {source_badge}
                    </div>
                    {'<button class="btn-copy" onclick="copyCardSql(this)">Copy SQL</button>' if agent_sql_raw else ""}
                  </div>
                  <pre class="query-code"><code>{agent_sql_highlighted}</code></pre>
                  {params_html}
                  {sql_err_html}
                </div>
              </div>

              <div class="query-col">
                <div class="query-card">
                  <div class="query-card-header">
                    <div class="query-card-title">
                      <span class="icon-ref">🎯</span> {ref_title}
                      <span class="query-source-tag source-golden">mode: {esc(r.compare)}</span>
                    </div>
                    {'<button class="btn-copy" onclick="copyCardSql(this)">Copy SQL</button>' if ref_sql_raw else ""}
                  </div>
                  <pre class="query-code"><code>{ref_code_display}</code></pre>
                </div>
              </div>
            </div>

            {uncapped_block}
            {diff_html}
            {answer_html}
            {judge_panel_html}
            {audit_html}
          </div>
        </div>
        """
        turn_cards.append(card_html)

    category_options = "".join(
        f'<option value="{esc(c)}">{esc(c)}</option>' for c in sorted(category_set)
    )
    cause_options = "".join(
        f'<option value="{esc(c)}">{esc(_human_cause(c))}</option>' for c in sorted(cause_set)
    )
    combos_options = (
        "".join(
            f'<option value="{esc(c)}">{esc(c)}</option>'
            for c in sorted({r.combo_label for r in run.results})
        )
        if len(run.combos) > 1
        else ""
    )

    combo_filter_html = (
        f'<div class="filter-group"><label>Combo:</label><select id="combo-filter" onchange="filterTurns()"><option value="all">All Combinations</option>{combos_options}</select></div>'
        if combos_options
        else ""
    )

    style = """
    :root {
      --bg-canvas: #0E1410;
      --bg-surface: #17201A;
      --bg-surface-elevated: #212D25;
      --bg-surface-hover: #29362D;
      --bg-code: #0B100D;
      --border: #3A493E;
      --border-subtle: #2B372E;
      --border-focus: rgba(164, 196, 164, 0.55);
      --text: #EEF2EA;
      --text-muted: #B9C5B9;
      --text-dim: #97A497;
      --brand: #A4C4A4;
      --brand-ink: #0E1410;
      --brand-glow: rgba(164, 196, 164, 0.14);
      --accent: #D9BC92;
      --pass: #A4C4A4;
      --pass-bg: rgba(164, 196, 164, 0.12);
      --pass-border: rgba(164, 196, 164, 0.30);
      --fail: #E38B7B;
      --fail-bg: rgba(227, 139, 123, 0.12);
      --fail-border: rgba(227, 139, 123, 0.32);
      --blocked: #E2B46C;
      --blocked-bg: rgba(226, 180, 108, 0.12);
      --blocked-border: rgba(226, 180, 108, 0.32);
      --not-scored: #97A497;
      --not-scored-bg: rgba(151, 164, 151, 0.10);
      --not-scored-border: rgba(151, 164, 151, 0.28);
      --shadow-sm: 0 1px 2px rgba(0,0,0,0.28);
      --shadow-md: 0 4px 10px -2px rgba(0,0,0,0.35);
      --shadow-lg: 0 10px 24px -4px rgba(0,0,0,0.45);
    }

    [data-theme="light"] {
      --bg-canvas: #F4F6F2;
      --bg-surface: #FFFFFF;
      --bg-surface-elevated: #EBF0E9;
      --bg-surface-hover: #DFE6DD;
      --bg-code: #111713;
      --border: #CBD5C9;
      --border-subtle: #DFE6DD;
      --border-focus: #4B6E4B;
      --text: #18211B;
      --text-muted: #465449;
      --text-dim: #667568;
      --brand: #4B6E4B;
      --brand-ink: #FFFFFF;
      --brand-glow: rgba(75, 110, 75, 0.12);
      --accent: #8C6D3F;
      --pass: #3E6B42;
      --pass-bg: #EBF3EB;
      --pass-border: #B6CFB8;
      --fail: #B44B3B;
      --fail-bg: #FBF0EE;
      --fail-border: #E8C0B8;
      --blocked: #9E6E24;
      --blocked-bg: #FBF5EA;
      --blocked-border: #E6CE9E;
      --not-scored: #5B695E;
      --not-scored-bg: #EDF1EC;
      --not-scored-border: #CBD5C9;
      --shadow-sm: 0 1px 2px rgba(0,0,0,0.04);
      --shadow-md: 0 4px 10px -2px rgba(0,0,0,0.07);
      --shadow-lg: 0 10px 20px -3px rgba(0,0,0,0.10);
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Inter", sans-serif;
      background: var(--bg-canvas);
      color: var(--text);
      line-height: 1.5;
      padding: 0 0 5rem 0;
      transition: background .2s ease, color .2s ease;
    }

    .container { max-width: 1440px; margin: 0 auto; padding: 0 1.5rem; }

    /* Top Nav / Header */
    .top-header {
      background: var(--bg-surface);
      border-bottom: 1px solid var(--border);
      position: sticky;
      top: 0;
      z-index: 100;
      backdrop-filter: blur(12px);
    }
    .top-header-inner {
      display: flex;
      align-items: center;
      justify-content: space-between;
      height: 70px;
    }
    .brand-group { display: flex; align-items: center; gap: .75rem; }
    .brand-icon {
      width: 34px; height: 34px;
      background: var(--bg-surface-elevated);
      border: 1px solid var(--border);
      border-radius: 8px;
      display: flex; align-items: center; justify-content: center;
      color: var(--text); font-weight: 700; font-size: .82rem;
      letter-spacing: -0.04em;
      font-family: ui-monospace, SFMono-Regular, "JetBrains Mono", Menlo, monospace;
    }
    .brand-title { font-size: 1.05rem; font-weight: 650; letter-spacing: -0.02em; color: var(--text); }
    .brand-title .brand-slash { color: var(--brand); margin: 0 1px; }
    .brand-name { color: var(--text-muted); font-weight: 500; margin-left: .6rem; padding-left: .6rem; border-left: 1px solid var(--border); font-size: .92rem; }

    .header-controls { display: flex; align-items: center; gap: .75rem; }
    .btn-theme {
      background: var(--bg-surface-elevated);
      border: 1px solid var(--border);
      color: var(--text);
      padding: .45rem .85rem;
      border-radius: 8px;
      font-size: .85rem;
      cursor: pointer;
      display: flex; align-items: center; gap: .4rem;
      transition: all .15s ease;
    }
    .btn-theme:hover { background: var(--bg-surface-hover); }

    /* Meta Ribbon */
    .meta-ribbon {
      margin-top: 1.5rem;
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 1rem; padding-bottom: 1rem; border-bottom: 1px solid var(--border-subtle);
    }
    .meta-pills { display: flex; flex-wrap: wrap; gap: .5rem; align-items: center; }
    .pill {
      background: var(--bg-surface-elevated);
      border: 1px solid var(--border);
      color: var(--text-muted);
      font-size: .78rem;
      padding: .25rem .6rem;
      border-radius: 6px;
      display: inline-flex; align-items: center; gap: .35rem;
    }
    .pill strong { color: var(--text); }
    .pill-btn { cursor: pointer; }
    .pill-btn:hover { background: var(--bg-surface-hover); color: var(--text); }

    /* KPI Grid */
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 1rem;
      margin: 1.5rem 0;
    }
    .kpi-card {
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.25rem;
      box-shadow: var(--shadow-sm);
      transition: transform .15s ease, box-shadow .15s ease;
    }
    .kpi-card:hover { transform: translateY(-2px); box-shadow: var(--shadow-md); }
    .kpi-label { font-size: .78rem; text-transform: uppercase; letter-spacing: .05em; color: var(--text-dim); font-weight: 600; margin-bottom: .25rem; }
    .kpi-val { font-size: 2rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1.1; color: var(--text); }
    .kpi-unit { font-size: 1rem; font-weight: 600; color: var(--text-dim); }
    .val-pass { color: var(--pass); }
    .val-fail { color: var(--fail); }
    .kpi-sub { font-size: .8rem; color: var(--text-muted); margin-top: .4rem; }
    .kpi-bar { height: 4px; background: var(--bg-surface-elevated); border-radius: 2px; margin-top: .6rem; overflow: hidden; }
    .kpi-bar-fill { height: 100%; background: var(--brand); border-radius: 2px; }
    .card-pill { font-size: .72rem; padding: .15rem .45rem; border-radius: 4px; margin-top: .5rem; display: inline-block; }
    .card-pill.accent { background: var(--brand-glow); color: var(--brand); border: 1px solid var(--pass-border); font-weight: 500; }

    /* Alert Banner */
    .alert-banner {
      display: flex; align-items: flex-start; gap: .75rem;
      padding: 1rem 1.25rem; border-radius: 10px; margin: 1.5rem 0;
      font-size: .88rem;
    }
    .alert-warning { background: var(--blocked-bg); border: 1px solid var(--blocked-border); color: var(--blocked); }
    [data-theme="light"] .alert-warning { color: #92400e; }
    .alert-icon { font-size: 1.2rem; }

    /* Workspace View Navigation */
    .workspace-nav {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: .75rem; margin: 1.15rem 0 1.35rem 0;
      padding: .45rem;
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      position: sticky; top: 76px; z-index: 80;
      box-shadow: var(--shadow-sm);
    }
    .workspace-tabs { display: flex; flex-wrap: wrap; gap: .35rem; align-items: center; }
    .workspace-tab {
      background: transparent; border: 1px solid transparent;
      color: var(--text-muted); padding: .48rem .9rem;
      border-radius: 8px; font-size: .84rem; font-weight: 600;
      cursor: pointer; display: inline-flex; align-items: center; gap: .45rem;
      transition: all .15s ease;
    }
    .workspace-tab:hover { background: var(--bg-surface-elevated); color: var(--text); }
    .workspace-tab.active {
      background: var(--brand); color: var(--brand-ink);
    }
    .workspace-badge {
      font-size: .72rem; font-weight: 700; padding: .1rem .45rem;
      border-radius: 999px; background: rgba(14, 20, 16, 0.14); color: inherit;
    }
    .workspace-badge.badge-alert { background: var(--fail-bg); color: var(--fail); border: 1px solid var(--fail-border); }
    .workspace-tab.active .workspace-badge.badge-alert { background: rgba(14, 20, 16, 0.18); color: var(--brand-ink); border-color: transparent; }
    .workspace-panel { display: none; }
    .workspace-panel.active { display: block; }
    .workspace-panel > .section-card { margin-bottom: 1.25rem; }
    .overview-highlights {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(270px, 1fr));
      gap: 1rem; margin-bottom: 1.5rem;
    }
    .highlight-card {
      background: var(--bg-surface); border: 1px solid var(--border);
      border-radius: 12px; padding: 1rem 1.15rem;
      display: flex; align-items: center; justify-content: space-between; gap: 1rem;
    }
    .highlight-card.highlight-fail { border-left: 3px solid var(--fail); }
    .highlight-card.highlight-pass { border-left: 3px solid var(--pass); }
    .highlight-card.highlight-warn { border-left: 3px solid var(--blocked); }
    .highlight-title { font-size: .88rem; font-weight: 700; color: var(--text); margin-bottom: .18rem; }
    .highlight-sub { font-size: .78rem; color: var(--text-muted); }

    /* Breakdowns & Slices */
    .breakdowns-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 1.25rem;
      margin-bottom: 2rem;
    }
    .section-card {
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.25rem;
    }
    .section-title { font-size: .92rem; font-weight: 700; text-transform: uppercase; letter-spacing: .04em; color: var(--text-muted); margin-bottom: 1rem; }
    .slice-row { display: flex; align-items: center; gap: .75rem; margin-bottom: .6rem; font-size: .85rem; }
    .slice-name { width: 100px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: var(--text); }
    .slice-bar-track { flex: 1; height: 6px; background: var(--bg-surface-elevated); border-radius: 3px; overflow: hidden; }
    .slice-bar-fill { height: 100%; border-radius: 3px; }
    .fill-pass { background: var(--pass); }
    .fill-warn { background: var(--blocked); }
    .fill-fail { background: var(--fail); }
    .slice-stat { width: 85px; text-align: right; font-size: .8rem; color: var(--text-dim); }
    .slice-pct { color: var(--text); font-weight: 600; }

    .causes-wrap { display: flex; flex-wrap: wrap; gap: .5rem; }
    .cause-chip {
      background: var(--bg-surface-elevated);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: .3rem .6rem;
      font-size: .8rem;
      display: inline-flex; align-items: center; gap: .4rem;
    }
    .cause-name { color: var(--text); }
    .cause-count {
      background: var(--fail-bg); color: var(--fail);
      border: 1px solid var(--fail-border);
      padding: .05rem .35rem; border-radius: 4px; font-weight: 700; font-size: .75rem;
    }

    /* Matrix Table */
    .table-wrap { overflow-x: auto; margin-top: .5rem; }
    .data-table { width: 100%; border-collapse: collapse; font-size: .85rem; text-align: left; }
    .data-table th, .data-table td { padding: .6rem .8rem; border-bottom: 1px solid var(--border); }
    .data-table th { background: var(--bg-surface-elevated); color: var(--text-dim); font-size: .75rem; text-transform: uppercase; font-weight: 600; }
    .matrix-diff-note { font-size: .8rem; color: var(--text-dim); margin-top: .75rem; }

    /* Explorer Controls Toolbar */
    .explorer-header {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 1rem; margin: 2.5rem 0 1rem 0;
    }
    .explorer-title-group { display: flex; align-items: center; gap: .75rem; }
    .explorer-title { font-size: 1.25rem; font-weight: 700; }
    .explorer-count { font-size: .85rem; color: var(--text-dim); }

    .toolbar {
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: .75rem 1rem;
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: .75rem;
      margin-bottom: 1.25rem;
    }
    .toolbar-left { display: flex; flex-wrap: wrap; align-items: center; gap: .75rem; flex: 1; }
    .search-box {
      position: relative; min-width: 240px; flex: 1; max-width: 380px;
    }
    .search-box input {
      width: 100%;
      background: var(--bg-surface-elevated);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: .5rem .75rem .5rem 2rem;
      color: var(--text);
      font-size: .85rem;
      outline: none;
      transition: border-color .15s ease;
    }
    .search-box input:focus { border-color: var(--border-focus); }
    .search-icon { position: absolute; left: .65rem; top: .6rem; color: var(--text-dim); font-size: .85rem; }

    .filter-tabs { display: flex; background: var(--bg-surface-elevated); border-radius: 8px; padding: 2px; }
    .filter-tab {
      background: none; border: none; color: var(--text-muted);
      padding: .4rem .75rem; border-radius: 6px; font-size: .8rem; font-weight: 600;
      cursor: pointer; transition: all .15s ease;
    }
    .filter-tab:hover { color: var(--text); }
    .filter-tab.active { background: var(--brand); color: #fff; }

    .filter-select {
      background: var(--bg-surface-elevated);
      border: 1px solid var(--border);
      color: var(--text);
      padding: .45rem .75rem;
      border-radius: 8px;
      font-size: .8rem;
      outline: none;
      cursor: pointer;
    }
    .btn-action {
      background: var(--bg-surface-elevated);
      border: 1px solid var(--border);
      color: var(--text);
      padding: .45rem .85rem;
      border-radius: 8px;
      font-size: .8rem;
      font-weight: 600;
      cursor: pointer;
      transition: all .15s ease;
    }
    .btn-action:hover { background: var(--bg-surface-hover); }

    /* Turn Cards (Accordions) */
    .turn-card {
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      margin-bottom: .75rem;
      overflow: hidden;
      box-shadow: var(--shadow-sm);
      transition: border-color .15s ease;
    }
    .turn-card.status-pass { border-left: 4px solid var(--pass); }
    .turn-card.status-fail { border-left: 4px solid var(--fail); }
    .turn-card.status-blocked { border-left: 4px solid var(--blocked); }
    .turn-card.status-not-scored { border-left: 4px solid var(--not-scored); }

    .turn-header {
      padding: .85rem 1.25rem;
      display: flex; align-items: center; justify-content: space-between;
      gap: 1rem;
      cursor: pointer;
      user-select: none;
      background: var(--bg-surface);
      transition: background .15s ease;
    }
    .turn-header:hover { background: var(--bg-surface-hover); }

    .turn-header-left { display: flex; align-items: center; gap: .75rem; flex: 1; min-width: 0; }
    .turn-id { font-weight: 700; font-size: .88rem; color: var(--text); white-space: nowrap; }
    .turn-num { color: var(--text-dim); font-weight: 500; font-size: .8rem; }
    .turn-q {
      color: var(--text-muted);
      font-size: .88rem;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      flex: 1;
    }
    .turn-header-right { display: flex; align-items: center; gap: .5rem; flex-shrink: 0; }

    .chevron { font-size: .75rem; color: var(--text-dim); transition: transform .2s ease; margin-left: .25rem; }
    .turn-card.open .chevron { transform: rotate(180deg); }

    /* Badges */
    .badge {
      display: inline-flex; align-items: center; gap: .25rem;
      padding: .15rem .5rem; border-radius: 6px;
      font-size: .72rem; font-weight: 700; text-transform: uppercase; letter-spacing: .03em;
    }
    .badge-pass { background: var(--pass-bg); color: var(--pass); border: 1px solid var(--pass-border); }
    .badge-fail { background: var(--fail-bg); color: var(--fail); border: 1px solid var(--fail-border); }
    .badge-blocked { background: var(--blocked-bg); color: var(--blocked); border: 1px solid var(--blocked-border); }
    .badge-not-scored { background: var(--not-scored-bg); color: var(--not-scored); border: 1px solid var(--not-scored-border); }

    .badge-mode { background: var(--bg-surface-elevated); color: var(--text-dim); border: 1px solid var(--border); }
    .badge-cat { background: var(--brand-glow); color: var(--brand); border: 1px solid var(--pass-border); }
    .badge-diff { background: var(--bg-surface-elevated); color: var(--text-muted); border: 1px solid var(--border); }
    .badge-lat { background: var(--bg-surface-elevated); color: var(--text-dim); border: 1px solid var(--border); }
    .badge-retry { background: var(--blocked-bg); color: var(--blocked); border: 1px solid var(--blocked-border); }
    .badge-tag { background: var(--bg-surface-elevated); color: var(--text-dim); border: 1px solid var(--border); text-transform: none; }
    .badge-combo { background: rgba(217, 188, 146, 0.12); color: var(--accent); border: 1px solid rgba(217, 188, 146, 0.30); text-transform: none; }

    /* Turn Body */
    .turn-body {
      display: none;
      padding: 1.25rem;
      border-top: 1px solid var(--border);
      background: var(--bg-canvas);
    }
    .turn-card.open .turn-body { display: block; }

    .verdict-banner {
      padding: .85rem 1rem; border-radius: 8px; margin-bottom: 1.25rem; font-size: .88rem;
    }
    .banner-pass { background: var(--pass-bg); border: 1px solid var(--pass-border); color: var(--text); }
    .banner-fail { background: var(--fail-bg); border: 1px solid var(--fail-border); color: var(--text); }
    .banner-blocked { background: var(--blocked-bg); border: 1px solid var(--blocked-border); color: var(--text); }
    .banner-not-scored { background: var(--not-scored-bg); border: 1px solid var(--not-scored-border); color: var(--text); }
    .cause-tag {
      background: var(--fail); color: #fff; font-weight: 700; font-size: .75rem;
      padding: .15rem .45rem; border-radius: 4px; display: inline-block; margin-right: .5rem;
    }
    .rescue-note {
      margin-top: .4rem; padding-top: .4rem; border-top: 1px solid var(--border-subtle);
      color: var(--accent); font-size: .82rem;
    }

    /* Queries Section */
    .queries-section {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(380px, 1fr));
      gap: 1rem;
      margin-bottom: 1.25rem;
    }
    .query-card {
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
      display: flex; flex-direction: column;
    }
    .query-card-header {
      padding: .5rem .85rem;
      background: var(--bg-surface-elevated);
      border-bottom: 1px solid var(--border);
      display: flex; align-items: center; justify-content: space-between;
      font-size: .8rem;
    }
    .query-card-title { display: flex; align-items: center; gap: .5rem; font-weight: 600; color: var(--text); }
    .query-source-tag { font-size: .7rem; padding: .1rem .4rem; border-radius: 4px; text-transform: uppercase; font-weight: 700; }
    .source-agent { background: rgba(16,185,129,0.15); color: #34d399; }
    .source-replayed { background: rgba(59,130,246,0.15); color: #60a5fa; }
    .source-golden { background: rgba(217, 188, 146, 0.14); color: var(--accent); }

    .btn-copy {
      background: var(--bg-surface);
      border: 1px solid var(--border);
      color: var(--text-dim);
      font-size: .75rem;
      padding: .2rem .5rem;
      border-radius: 5px;
      cursor: pointer;
      transition: all .15s ease;
    }
    .btn-copy:hover { color: var(--text); border-color: var(--border-focus); }
    .btn-copy.copied { background: var(--pass-bg); color: var(--pass); border-color: var(--pass-border); }

    .query-code {
      background: var(--bg-code);
      padding: 1rem;
      font-family: ui-monospace, "SFMono-Regular", "SF Mono", Menlo, Consolas, monospace;
      font-size: .83rem;
      color: #e2e8f0;
      overflow-x: auto;
      white-space: pre-wrap;
      word-break: break-word;
      overflow-wrap: break-word;
      flex: 1;
      line-height: 1.5;
    }
    .query-params {
      padding: .5rem 1rem;
      background: var(--bg-surface-elevated);
      border-top: 1px solid var(--border);
      font-size: .78rem;
      color: var(--text-muted);
    }
    .query-meta-tag { color: var(--text-dim); font-weight: 600; }
    .query-error {
      background: var(--fail-bg);
      border-top: 1px solid var(--fail-border);
      color: var(--fail);
      padding: .6rem 1rem;
      font-size: .8rem;
    }

    /* SQL Token Highlighting */
    .tok-kwd { color: #93c5fd; font-weight: 700; }
    .tok-fn { color: #D9BC92; font-weight: 600; }
    .tok-str { color: #86efac; }
    .tok-num { color: #fdba74; }
    .tok-cmt { color: #64748b; font-style: italic; }
    .tok-empty { color: #64748b; font-style: italic; }

    /* Uncapped box */
    .uncapped-box {
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: .75rem 1rem;
      margin-bottom: 1.25rem;
      font-size: .85rem;
    }
    .uncapped-header { display: flex; align-items: center; gap: .6rem; flex-wrap: wrap; }

    /* Data Diff Box */
    .data-diff-box {
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: .85rem 1rem;
      margin-bottom: 1.25rem;
      font-size: .85rem;
    }
    .diff-header { display: flex; flex-wrap: wrap; gap: 1.5rem; margin-bottom: .6rem; border-bottom: 1px solid var(--border-subtle); padding-bottom: .5rem; }
    .diff-metric { color: var(--text-muted); }
    .diff-metric strong { color: var(--text); }
    .diff-row { display: flex; align-items: center; gap: .75rem; margin-top: .4rem; }
    .diff-lbl { color: var(--text-dim); font-size: .8rem; width: 100px; flex-shrink: 0; }
    .diff-chips { display: flex; flex-wrap: wrap; gap: .35rem; }
    .diff-chip { font-size: .75rem; padding: .15rem .45rem; border-radius: 4px; font-family: monospace; }
    .diff-missing { background: rgba(244, 63, 94, 0.15); color: #fb7185; border: 1px solid rgba(244, 63, 94, 0.3); }
    .diff-spurious { background: rgba(245, 158, 11, 0.15); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.3); }
    .diff-more { background: var(--bg-surface-elevated); color: var(--text-dim); border: 1px solid var(--border); font-size: .7rem; }

    /* Prompt / Question Box */
    .prompt-box {
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-left: 3px solid var(--accent, var(--brand));
      border-radius: 8px;
      padding: .85rem 1rem;
      margin-bottom: 1.25rem;
      font-size: .88rem;
    }
    .prompt-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.75rem;
      margin-bottom: .45rem;
    }
    .prompt-title-wrap {
      display: flex;
      align-items: center;
      gap: 0.45rem;
      color: var(--text-dim);
      font-size: .78rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }
    .prompt-icon {
      font-size: .95rem;
    }
    .prompt-text {
      color: var(--text);
      font-size: .92rem;
      font-weight: 500;
      line-height: 1.55;
      word-break: break-word;
      user-select: text;
    }

    /* Answer Box */
    .answer-box {
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: .85rem 1rem;
      margin-bottom: 1.25rem;
      font-size: .85rem;
      transition: all 0.2s ease;
    }
    .answer-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.75rem;
      margin-bottom: .5rem;
    }
    .answer-title-wrap {
      display: flex;
      align-items: center;
      gap: 0.5rem;
      color: var(--text-dim);
      font-size: .78rem;
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }
    .answer-meta {
      font-size: 0.72rem;
      color: var(--text-muted);
      text-transform: none;
      font-weight: 500;
    }
    .answer-actions {
      display: flex;
      align-items: center;
      gap: 0.4rem;
    }
    .btn-sm-action {
      background: var(--bg-surface-elevated);
      border: 1px solid var(--border);
      color: var(--text-muted);
      font-size: 0.72rem;
      font-weight: 600;
      padding: 0.2rem 0.6rem;
      border-radius: 5px;
      cursor: pointer;
      line-height: 1.2;
      transition: all 0.15s ease;
    }
    .btn-sm-action:hover {
      background: var(--border-subtle);
      color: var(--text);
      border-color: var(--border-focus);
    }
    .btn-sm-action.copied {
      background: var(--pass-soft);
      color: var(--pass);
      border-color: var(--pass);
    }
    .answer-content {
      color: var(--text);
      line-height: 1.5;
      word-break: break-word;
      font-family: inherit;
    }
    .answer-content.answer-raw {
      font-size: 0.82rem;
      background: var(--bg);
      padding: 0.75rem;
      border-radius: 6px;
      border: 1px solid var(--border);
      margin: 0.35rem 0 0 0;
    }
    .answer-content.collapsible.collapsed {
      max-height: 6.2em;
      overflow: hidden;
      position: relative;
      mask-image: linear-gradient(to bottom, black 50%, transparent 100%);
      -webkit-mask-image: linear-gradient(to bottom, black 50%, transparent 100%);
    }
    .answer-content.collapsible.expanded {
      max-height: none;
      overflow: visible;
      mask-image: none;
      -webkit-mask-image: none;
    }
    .answer-table-badge {
      display: inline-flex;
      align-items: center;
      gap: 0.25rem;
      font-size: 0.68rem;
      font-weight: 600;
      color: var(--accent);
      background: rgba(217, 188, 146, 0.12);
      border: 1px solid rgba(217, 188, 146, 0.30);
      border-radius: 12px;
      padding: 0.12rem 0.5rem;
      margin-left: 0.4rem;
    }

    /* Markdown Elements in Agent Response */
    .md-table-wrap {
      width: 100%;
      overflow-x: auto;
      margin: 0.6rem 0;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--bg-surface);
      box-shadow: 0 1px 3px rgba(0, 0, 0, 0.15);
    }
    .md-table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.82rem;
      text-align: left;
    }
    .md-table th {
      background: var(--bg-hover);
      color: var(--text-dim);
      font-weight: 700;
      padding: 0.6rem 0.85rem;
      border-bottom: 2px solid var(--border);
      white-space: nowrap;
      text-transform: uppercase;
      font-size: 0.72rem;
      letter-spacing: 0.03em;
    }
    .md-table td {
      padding: 0.55rem 0.85rem;
      border-bottom: 1px solid var(--border);
      color: var(--text);
      vertical-align: top;
      line-height: 1.45;
    }
    .md-table tbody tr:last-child td {
      border-bottom: none;
    }
    .md-table tbody tr:nth-child(even) {
      background: rgba(255, 255, 255, 0.015);
    }
    .md-table tbody tr:hover {
      background: rgba(255, 255, 255, 0.04);
    }
    .md-para {
      margin: 0.35rem 0;
      color: var(--text);
      line-height: 1.5;
    }
    .md-list {
      margin: 0.4rem 0 0.4rem 1.4rem;
      padding: 0;
      color: var(--text);
    }
    .md-list li {
      margin-bottom: 0.2rem;
    }
    .md-code-block {
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 0.6rem 0.85rem;
      overflow-x: auto;
      font-size: 0.8rem;
      margin: 0.5rem 0;
    }

    /* Audit Box */
    .audit-box {
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: .85rem 1rem;
      font-size: .82rem;
    }
    .audit-header { color: var(--text-dim); font-size: .75rem; text-transform: uppercase; margin-bottom: .4rem; }
    .audit-item { margin-bottom: .3rem; display: flex; align-items: center; gap: .5rem; flex-wrap: wrap; }
    .audit-name { color: var(--text-dim); font-weight: 600; }
    .audit-warning { color: #f59e0b; }

    /* AI Judge Summary Breakdown */
    .judge-summary-card { margin-bottom: 1.5rem; }
    .judge-summary-head {
      display: flex; align-items: center; justify-content: space-between;
      flex-wrap: wrap; gap: .75rem; margin-bottom: .9rem;
    }
    .judge-summary-pills { display: flex; flex-wrap: wrap; gap: .45rem; }
    .judge-summary-table td { vertical-align: middle; }
    .judge-table-metric { display: flex; align-items: center; gap: .45rem; flex-wrap: wrap; }
    .judge-table-criteria {
      font-size: .76rem; color: var(--text-dim); margin-top: .2rem;
      max-width: 460px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }
    .judge-summary-bar-wrap { display: flex; align-items: center; gap: .6rem; min-width: 190px; }
    .judge-summary-stat { font-size: .8rem; color: var(--text-muted); white-space: nowrap; }
    .judge-summary-stat strong { color: var(--text); }
    .judge-meta-line { font-size: .78rem; color: var(--text-dim); font-weight: 500; }
    .j-role-text {
      font-size: .72rem; font-weight: 500; color: var(--text-dim);
      padding: .05rem .4rem; border-radius: 4px;
      border: 1px solid var(--border); background: transparent;
    }
    .j-tag {
      display: inline-flex; align-items: center; padding: .08rem .45rem;
      border-radius: 4px; font-size: .7rem; font-weight: 600; letter-spacing: .02em;
    }
    .j-tag-pass { color: var(--text-muted); background: var(--bg-surface); border: 1px solid var(--border); }
    .j-tag-fail { color: var(--fail); background: var(--fail-bg); border: 1px solid var(--fail-border); }
    .j-tag-warn { color: var(--blocked); background: var(--blocked-bg); border: 1px solid var(--blocked-border); }
    .j-tag-note { color: var(--text-muted); background: var(--bg-surface); border: 1px solid var(--border); }
    .j-label-pills { display: flex; flex-wrap: wrap; gap: .35rem; }
    .j-label-pill {
      display: inline-flex; align-items: center; gap: .25rem;
      padding: .08rem .45rem; border-radius: 4px;
      font-size: .74rem; font-weight: 500; color: var(--text-muted);
      background: var(--bg-surface-elevated); border: 1px solid var(--border);
    }
    .judge-findings-box {
      background: var(--bg-surface-elevated);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: .75rem .9rem;
      margin-bottom: 1rem;
    }
    .judge-findings-head {
      display: flex; align-items: center; justify-content: space-between;
      gap: .5rem; margin-bottom: .55rem; flex-wrap: wrap;
    }
    .judge-findings-title { font-size: .8rem; font-weight: 700; color: var(--text); }
    .judge-findings-list { display: flex; flex-direction: column; gap: .4rem; }
    .judge-finding-row {
      width: 100%; text-align: left; cursor: pointer;
      display: flex; align-items: center; gap: .6rem; flex-wrap: wrap;
      background: var(--bg-surface); border: 1px solid var(--border);
      border-radius: 6px; padding: .45rem .7rem; color: var(--text);
      font-size: .8rem; transition: background .15s ease, border-color .15s ease;
    }
    .judge-finding-row:hover { background: var(--bg-surface-hover); border-color: var(--text-dim); }
    .judge-finding-id { font-weight: 700; color: var(--text); white-space: nowrap; }
    .judge-finding-metric { color: var(--text-muted); font-weight: 600; white-space: nowrap; }
    .judge-finding-text {
      color: var(--text-muted); flex: 1; min-width: 180px;
      white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }
    .judge-finding-go { color: var(--text-dim); font-size: .75rem; font-weight: 600; margin-left: auto; }
    .judge-quiet-note {
      font-size: .8rem; color: var(--text-dim); margin-bottom: .9rem;
      padding: .45rem .75rem; border-radius: 6px;
      background: var(--bg-surface-elevated); border: 1px solid var(--border-subtle);
    }
    .judge-budget-warn {
      font-size: .8rem; color: var(--blocked); margin-bottom: .8rem;
      padding: .5rem .75rem; border-radius: 6px;
      background: var(--blocked-bg); border: 1px solid var(--blocked-border);
    }

    /* AI Judge Turn Evaluation Panel */
    .judge-panel {
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: .85rem 1rem;
      margin-bottom: 1rem;
      font-size: .83rem;
    }
    .judge-panel-header {
      display: flex; align-items: center; justify-content: space-between;
      gap: .75rem; margin-bottom: .65rem; flex-wrap: wrap;
    }
    .judge-panel-title {
      font-size: .75rem; font-weight: 700; text-transform: uppercase;
      letter-spacing: .04em; color: var(--text-dim);
    }
    .judge-metric-list { display: flex; flex-direction: column; gap: .55rem; }
    .judge-metric-card {
      background: var(--bg-surface-elevated);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: .7rem .85rem;
    }
    .judge-metric-card.judge-card-fail { border-color: var(--fail-border); }
    .judge-metric-top {
      display: flex; align-items: center; justify-content: space-between;
      gap: .5rem; flex-wrap: wrap;
    }
    .judge-metric-left, .judge-metric-right {
      display: flex; align-items: center; gap: .45rem; flex-wrap: wrap;
    }
    .judge-metric-name { font-weight: 700; color: var(--text); font-size: .85rem; }
    .judge-criteria {
      margin-top: .4rem; font-size: .77rem; color: var(--text-dim); line-height: 1.45;
    }
    .judge-field-lbl { font-weight: 600; color: var(--text-muted); }
    .judge-score-row {
      display: flex; align-items: center; gap: .85rem; margin-top: .5rem; flex-wrap: wrap;
    }
    .judge-score-nums { font-size: .79rem; color: var(--text-muted); min-width: 165px; }
    .judge-score-nums strong { color: var(--text); }
    .judge-score-track {
      position: relative; flex: 1; min-width: 140px; height: 6px;
      background: var(--bg-surface); border: 1px solid var(--border);
      border-radius: 4px; overflow: visible;
    }
    .judge-score-fill { height: 100%; border-radius: 3px; opacity: .85; }
    .judge-score-fill.fill-pass { background: var(--text-dim); }
    .judge-score-fill.fill-fail { background: var(--fail); }
    .judge-threshold-mark {
      position: absolute; top: -3px; width: 2px; height: 10px;
      background: var(--text-muted); border-radius: 1px; transform: translateX(-1px);
    }
    .judge-reason {
      margin-top: .5rem; color: var(--text-muted); font-size: .82rem; line-height: 1.5;
    }
    .judge-skipped-footer {
      margin-top: .55rem; padding-top: .45rem; border-top: 1px solid var(--border-subtle);
      font-size: .76rem; color: var(--text-dim);
      display: flex; flex-wrap: wrap; align-items: center; gap: .35rem;
    }
    .judge-skipped-chip {
      padding: .08rem .45rem; border-radius: 4px;
      background: var(--bg-surface-elevated); border: 1px solid var(--border-subtle);
    }

    .metric-slug {
      font-family: 'JetBrains Mono', ui-monospace, monospace; font-size: .72rem;
      color: var(--text-dim); background: rgba(148, 163, 184, 0.1);
      padding: .05rem .35rem; border-radius: 4px; margin-left: .25rem; font-weight: 500;
    }
    .turn-cause-pill {
      background: rgba(239, 68, 68, 0.12); color: var(--fail);
      border: 1px solid rgba(239, 68, 68, 0.25); font-size: .72rem;
      padding: .12rem .5rem; border-radius: 6px; font-weight: 600; white-space: nowrap;
    }
    .rubric-details { margin-top: .25rem; }
    .rubric-summary {
      cursor: pointer; font-size: .76rem; color: var(--accent-soft);
      font-weight: 500; list-style: none; display: inline-flex; align-items: center; gap: .3rem;
    }
    .rubric-summary:hover { text-decoration: underline; }
    .rubric-body {
      margin-top: .35rem; padding: .5rem .65rem; border-radius: 6px;
      background: var(--bg-surface-elevated); border: 1px solid var(--border);
      font-size: .77rem; color: var(--text-muted); line-height: 1.45; white-space: pre-wrap;
    }
    .findings-filter-bar {
      display: flex; flex-wrap: wrap; align-items: center; gap: .5rem;
      margin-bottom: .65rem;
    }
    .findings-search {
      flex: 1; min-width: 200px;
      background: var(--bg-surface); border: 1px solid var(--border);
      color: var(--text); border-radius: 7px; padding: .38rem .65rem; font-size: .8rem;
      outline: none; transition: border-color .15s;
    }
    .findings-search:focus { border-color: var(--accent); }
    .btn-sm-action {
      background: var(--bg-surface-elevated); color: var(--text-muted);
      border: 1px solid var(--border); border-radius: 6px; padding: .24rem .55rem;
      font-size: .75rem; font-weight: 600; cursor: pointer; transition: all .15s; white-space: nowrap;
    }
    .btn-sm-action:hover { border-color: var(--accent); color: var(--text); }
    .judge-pass-compact {
      margin-top: .45rem; border: 1px solid var(--border); border-radius: 8px;
      background: rgba(16, 185, 129, 0.04); padding: .45rem .7rem;
    }
    .judge-pass-compact > summary {
      cursor: pointer; font-size: .79rem; font-weight: 600; color: var(--pass);
    }
    .judge-pass-compact[open] > .judge-metric-list { margin-top: .55rem; }
    .judge-reason-more { margin-top: .35rem; }
    .judge-reason-more > summary {
      cursor: pointer; font-size: .76rem; color: var(--accent-soft); font-weight: 600;
    }
    .judge-reason-full {
      margin-top: .3rem; padding: .45rem .6rem; border-radius: 6px;
      background: var(--bg-surface); border: 1px solid var(--border-subtle);
      color: var(--text-muted); font-size: .8rem; line-height: 1.5; white-space: pre-wrap;
    }
    .muted { color: var(--text-dim); }

    /* Metrics Info Buttons */
    .metric-info-btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 17px;
      height: 17px;
      border-radius: 50%;
      background: var(--bg-surface-elevated);
      border: 1px solid var(--border);
      color: var(--text-dim);
      font-size: 11px;
      font-weight: 700;
      font-style: italic;
      font-family: serif;
      cursor: pointer;
      margin-left: 6px;
      vertical-align: middle;
      padding: 0;
      line-height: 1;
      transition: all 0.15s ease;
    }
    .metric-info-btn:hover {
      background: var(--brand);
      color: #ffffff;
      border-color: var(--brand);
      transform: scale(1.15);
    }
    .btn-guide-pill {
      display: inline-flex;
      align-items: center;
      gap: 0.4rem;
      background: var(--bg-surface);
      border: 1px solid var(--border);
      color: var(--text-muted);
      padding: 0.25rem 0.75rem;
      border-radius: 20px;
      font-size: 0.8rem;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.15s ease;
      margin-left: 0.75rem;
    }
    .btn-guide-pill:hover {
      background: var(--brand);
      color: #ffffff;
      border-color: var(--brand);
    }
    .metric-info-btn-inline {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 15px;
      height: 15px;
      border-radius: 50%;
      background: rgba(255, 255, 255, 0.15);
      font-size: 10px;
      font-weight: 700;
      font-style: italic;
      font-family: serif;
    }
    .metric-pass { color: var(--pass) !important; }
    .metric-fail { color: var(--fail) !important; }

    /* Modal Backdrop & Dialog */
    .modal-backdrop {
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(0, 0, 0, 0.75);
      backdrop-filter: blur(6px);
      -webkit-backdrop-filter: blur(6px);
      z-index: 2000;
      align-items: center;
      justify-content: center;
      padding: 1.5rem;
    }
    .modal-backdrop.open {
      display: flex;
    }
    .modal-card {
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-radius: 16px;
      width: 100%;
      max-width: 840px;
      max-height: 88vh;
      display: flex;
      flex-direction: column;
      box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.6);
      animation: modalSlideUp 0.2s cubic-bezier(0.16, 1, 0.3, 1);
    }
    @keyframes modalSlideUp {
      from { transform: translateY(12px) scale(0.98); opacity: 0; }
      to { transform: translateY(0) scale(1); opacity: 1; }
    }
    .modal-header {
      padding: 1.25rem 1.5rem;
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 1rem;
      flex-shrink: 0;
    }
    .modal-title {
      font-size: 1.25rem;
      font-weight: 700;
      color: var(--text);
      margin: 0 0 0.25rem 0;
    }
    .modal-subtitle {
      font-size: 0.85rem;
      color: var(--text-muted);
      margin: 0;
      line-height: 1.4;
    }
    .modal-close-btn {
      background: var(--bg-surface-elevated);
      border: 1px solid var(--border);
      color: var(--text-muted);
      font-size: 1.4rem;
      width: 32px;
      height: 32px;
      border-radius: 8px;
      display: flex;
      align-items: center;
      justify-content: center;
      cursor: pointer;
      line-height: 1;
      padding: 0;
      transition: all 0.15s ease;
      flex-shrink: 0;
    }
    .modal-close-btn:hover {
      background: var(--fail);
      color: #fff;
      border-color: var(--fail);
    }
    .modal-tabs {
      display: flex;
      gap: 0.5rem;
      padding: 0.75rem 1.5rem;
      border-bottom: 1px solid var(--border-subtle);
      background: var(--bg-canvas);
      overflow-x: auto;
      flex-shrink: 0;
      align-items: center;
    }
    .modal-tab {
      background: var(--bg-surface);
      border: 1px solid var(--border);
      color: var(--text-muted);
      padding: 0.45rem 0.95rem;
      border-radius: 20px;
      font-size: 0.82rem;
      font-weight: 600;
      cursor: pointer;
      white-space: nowrap;
      transition: all 0.15s ease;
      line-height: 1.2;
      flex-shrink: 0;
    }
    .modal-tab:hover {
      color: var(--text);
      border-color: var(--border-focus);
    }
    .modal-tab.active {
      background: var(--brand);
      color: #ffffff;
      border-color: var(--brand);
    }
    .modal-body {
      padding: 1.5rem;
      overflow-y: auto;
      flex: 1 1 auto;
      min-height: 0;
      display: flex;
      flex-direction: column;
      gap: 1.25rem;
    }
    .modal-footer {
      padding: 0.85rem 1.5rem;
      border-top: 1px solid var(--border);
      display: flex;
      justify-content: flex-end;
      background: var(--bg-surface);
      border-radius: 0 0 16px 16px;
      flex-shrink: 0;
    }
    .btn-modal-close {
      background: var(--brand);
      color: #ffffff;
      border: none;
      padding: 0.5rem 1.25rem;
      border-radius: 8px;
      font-size: 0.85rem;
      font-weight: 600;
      cursor: pointer;
      transition: opacity 0.15s ease;
    }
    .btn-modal-close:hover {
      opacity: 0.9;
    }

    /* Explainer Cards inside Modal */
    .metric-explainer-card {
      background: var(--bg-surface-elevated);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.25rem;
    }
    .explainer-head {
      display: flex;
      align-items: center;
      gap: 0.85rem;
      margin-bottom: 0.85rem;
    }
    .explainer-icon {
      font-size: 1.4rem;
      width: 42px;
      height: 42px;
      background: var(--bg-canvas);
      border: 1px solid var(--border);
      border-radius: 10px;
      display: flex;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
    }
    .explainer-title {
      font-size: 1.1rem;
      font-weight: 700;
      color: var(--text);
      margin: 0;
    }
    .explainer-tagline {
      font-size: 0.82rem;
      color: var(--brand);
      font-weight: 500;
    }
    .explainer-body {
      font-size: 0.88rem;
      line-height: 1.55;
      color: var(--text-muted);
    }
    .explainer-body p {
      margin: 0 0 0.65rem 0;
    }
    .explainer-body ul {
      margin: 0.4rem 0 0.85rem 1.25rem;
      padding: 0;
    }
    .explainer-body li {
      margin-bottom: 0.35rem;
    }
    .formula-box {
      background: var(--bg-canvas);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 0.65rem 0.9rem;
      margin: 0.75rem 0;
    }
    .formula-label {
      display: block;
      font-size: 0.75rem;
      text-transform: uppercase;
      color: var(--text-dim);
      font-weight: 700;
      letter-spacing: 0.04em;
      margin-bottom: 0.25rem;
    }
    .formula-box code {
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      color: var(--text);
      font-size: 0.86rem;
      font-weight: 600;
    }
    .example-box {
      background: var(--brand-glow);
      border-left: 3px solid var(--brand);
      padding: 0.85rem 1.1rem;
      border-radius: 0 8px 8px 0;
      margin-top: 0.85rem;
      font-size: 0.85rem;
    }
    .example-title {
      font-weight: 700;
      color: var(--text);
      margin-bottom: 0.35rem;
    }
    .summary-table-wrap {
      overflow-x: auto;
    }
    .metrics-summary-table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.83rem;
      background: var(--bg-surface-elevated);
      border-radius: 10px;
      overflow: hidden;
      border: 1px solid var(--border);
    }
    .metrics-summary-table th {
      background: var(--bg-canvas);
      text-align: left;
      padding: 0.75rem 1rem;
      font-weight: 700;
      color: var(--text);
      border-bottom: 1px solid var(--border);
    }
    .metrics-summary-table td {
      padding: 0.75rem 1rem;
      border-bottom: 1px solid var(--border-subtle);
      color: var(--text-muted);
      vertical-align: top;
      line-height: 1.45;
    }
    .metrics-summary-table tr:last-child td {
      border-bottom: none;
    }

    .cause-clickable {
      cursor: pointer;
      transition: all .15s ease;
    }
    .cause-clickable:hover {
      transform: translateY(-1px);
      box-shadow: var(--shadow-sm);
      border-color: var(--fail);
    }
    .cards-empty-state {
      text-align: center;
      padding: 3.5rem 1.5rem;
      background: var(--bg-surface);
      border: 1px dashed var(--border);
      border-radius: 12px;
      margin: 1rem 0;
    }
    .empty-icon { font-size: 2rem; margin-bottom: .5rem; }
    .empty-title { font-size: 1.1rem; font-weight: 700; color: var(--text); margin-bottom: .25rem; }
    .empty-desc { font-size: .85rem; color: var(--text-muted); margin-bottom: 1rem; }

    /* Pagination Bar */
    .pagination-bar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 1rem;
      padding: 0.85rem 1.25rem;
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      margin-top: 1.25rem;
      font-size: 0.85rem;
      color: var(--text-muted);
      box-shadow: var(--shadow-sm);
    }
    .pagination-info {
      font-weight: 500;
      color: var(--text-muted);
    }
    .pagination-info span {
      color: var(--text);
      font-weight: 600;
    }
    .pagination-controls {
      display: flex;
      align-items: center;
      gap: 0.35rem;
    }
    .pagination-numbers {
      display: flex;
      align-items: center;
      gap: 0.25rem;
    }
    .btn-page {
      background: var(--bg-surface-elevated);
      border: 1px solid var(--border);
      color: var(--text-muted);
      min-width: 34px;
      height: 34px;
      padding: 0 0.5rem;
      border-radius: 6px;
      font-size: 0.82rem;
      font-weight: 600;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      cursor: pointer;
      transition: all 0.15s ease;
      line-height: 1;
    }
    .btn-page:hover:not(:disabled) {
      background: var(--border-subtle);
      color: var(--text);
      border-color: var(--border-focus);
    }
    .btn-page.active {
      background: var(--brand);
      color: #ffffff;
      border-color: var(--brand);
    }
    .btn-page:disabled {
      opacity: 0.35;
      cursor: not-allowed;
    }
    .page-ellipsis {
      padding: 0 0.35rem;
      color: var(--text-dim);
      font-weight: 600;
      user-select: none;
    }
    .pagination-size {
      display: flex;
      align-items: center;
      gap: 0.5rem;
    }
    .page-size-select {
      background: var(--bg-surface-elevated);
      border: 1px solid var(--border);
      color: var(--text);
      padding: 0.35rem 0.65rem;
      border-radius: 6px;
      font-size: 0.8rem;
      outline: none;
      cursor: pointer;
    }
    .pagination-bar.judge-findings-pagination {
      margin-top: .75rem;
      padding: .55rem .85rem;
      border-radius: 8px;
      box-shadow: none;
      font-size: .8rem;
    }

    /* Responsive adjustments */
    @media (max-width: 768px) {
      .workspace-nav { position: static; }
      .top-header-inner { flex-direction: column; height: auto; padding: 1rem 0; gap: .75rem; }
      .queries-section { grid-template-columns: 1fr; }
      .toolbar { flex-direction: column; align-items: stretch; }
      .search-box { max-width: 100%; }
      .turn-header { flex-direction: column; align-items: flex-start; gap: .5rem; }
      .turn-header-left { width: 100%; }
      .turn-header-right { width: 100%; justify-content: flex-start; }
      .pagination-bar { flex-direction: column; align-items: center; gap: 0.75rem; text-align: center; }
      .pagination-controls { flex-wrap: wrap; justify-content: center; }
    }

    /* Print styles for PDF and reports */
    @media print {
      body { background: #fff !important; color: #000 !important; }
      .top-header, .workspace-nav, .toolbar, .btn-theme, .btn-copy, .btn-action, .btn-guide-pill, .metric-info-btn, .modal-backdrop, .pagination-bar { display: none !important; }
      .workspace-panel { display: block !important; margin-bottom: 1.5rem !important; }
      .turn-card .turn-body { display: block !important; }
      .turn-card { break-inside: avoid; border: 1px solid #ccc !important; margin-bottom: 1rem !important; }
      .container { max-width: 100% !important; padding: 0 !important; }
      .kpi-card, .section-card, .data-diff-box, .query-card { break-inside: avoid; border: 1px solid #ddd !important; }
    }
    """

    script = """
    function toggleTheme() {
      const doc = document.documentElement;
      const current = doc.getAttribute('data-theme') || 'dark';
      const next = current === 'dark' ? 'light' : 'dark';
      doc.setAttribute('data-theme', next);
      try {
        localStorage.setItem('mindzeval-theme', next);
      } catch (err) {}
    }

    (function initTheme() {
      let saved = null;
      try {
        saved = localStorage.getItem('mindzeval-theme');
      } catch (err) {}
      if (saved) {
        document.documentElement.setAttribute('data-theme', saved);
      } else if (window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches) {
        document.documentElement.setAttribute('data-theme', 'light');
      } else {
        document.documentElement.setAttribute('data-theme', 'dark');
      }
    })();

    function toggleCard(card) {
      card.classList.toggle('open');
    }

    function toggleAll(expand) {
      document.querySelectorAll('.turn-card').forEach(card => {
        if (expand) card.classList.add('open');
        else card.classList.remove('open');
      });
    }

    function setVerdictFilter(btn) {
      document.querySelectorAll('.filter-tab').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      filterTurns();
    }

    function parsePageTarget(page, totalPages) {
      if (page === 'last') return totalPages;
      if (page === 'first') return 1;
      let target = (typeof page === 'number') ? page : parseInt(page, 10);
      if (isNaN(target) || target < 1) return 1;
      if (target > totalPages) return totalPages;
      return target;
    }

    function computePageWindow(total, page, size) {
      const totalPages = size === -1 ? 1 : Math.max(1, Math.ceil(total / size));
      const clampedPage = Math.min(Math.max(1, page), totalPages);
      const startIdx = size === -1 ? 0 : (clampedPage - 1) * size;
      const endIdx = size === -1 ? total : Math.min(startIdx + size, total);
      return { totalPages, page: clampedPage, startIdx, endIdx };
    }

    function renderPageNumberButtons(numbersContainer, current, total, onSelect) {
      if (!numbersContainer) return;
      numbersContainer.innerHTML = '';
      if (total <= 1) return;
      const pageNumbers = getPageNumbers(current, total);
      pageNumbers.forEach(p => {
        if (p === '...') {
          const ellipsis = document.createElement('span');
          ellipsis.className = 'page-ellipsis';
          ellipsis.setAttribute('aria-hidden', 'true');
          ellipsis.textContent = '...';
          numbersContainer.appendChild(ellipsis);
        } else {
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'btn-page' + (p === current ? ' active' : '');
          btn.textContent = p;
          btn.setAttribute('aria-label', 'Page ' + p);
          if (p === current) {
            btn.setAttribute('aria-current', 'page');
          }
          btn.onclick = () => onSelect(p);
          numbersContainer.appendChild(btn);
        }
      });
    }

    let currentPage = 1;
    let pageSize = 25;
    let totalPages = 1;
    let currentFilteredCards = [];

    function initPagination() {
      currentFilteredCards = Array.from(document.querySelectorAll('.turn-card'));
      renderPagination(false);
    }

    function sortTurnsList(cards, sortMode) {
      if (sortMode === 'failures_first') {
        const rank = { FAIL: 0, BLOCKED: 1, NOT_SCORED: 2, PASS: 3 };
        return cards.slice().sort((a, b) => {
          const ra = rank[a.dataset.verdict] ?? 4;
          const rb = rank[b.dataset.verdict] ?? 4;
          if (ra !== rb) return ra - rb;
          return (Number(a.dataset.idx) || 0) - (Number(b.dataset.idx) || 0);
        });
      }
      if (sortMode === 'slowest') {
        return cards.slice().sort((a, b) => {
          const la = Number(a.dataset.lat) || 0;
          const lb = Number(b.dataset.lat) || 0;
          if (lb !== la) return lb - la;
          return (Number(a.dataset.idx) || 0) - (Number(b.dataset.idx) || 0);
        });
      }
      return cards.slice().sort((a, b) => (Number(a.dataset.idx) || 0) - (Number(b.dataset.idx) || 0));
    }

    function filterTurns() {
      const query = document.getElementById('search-input').value.toLowerCase().trim();
      const activeTab = document.querySelector('.filter-tab.active');
      const verdictFilter = activeTab ? activeTab.dataset.verdict : 'ALL';
      const catEl = document.getElementById('cat-filter');
      const categoryFilter = catEl ? catEl.value : 'all';
      const causeEl = document.getElementById('cause-filter');
      const causeFilter = causeEl ? causeEl.value : 'all';
      const comboEl = document.getElementById('combo-filter');
      const comboFilter = comboEl ? comboEl.value : 'all';
      const sortEl = document.getElementById('sort-select');
      const sortMode = sortEl ? sortEl.value : 'original';

      const container = document.getElementById('cards-container');
      const emptyEl = document.getElementById('cards-empty');
      const allCards = sortTurnsList(Array.from(document.querySelectorAll('.turn-card')), sortMode);
      if (container) {
        allCards.forEach(c => container.insertBefore(c, emptyEl));
      }

      currentFilteredCards = allCards.filter(card => {
        const v = card.dataset.verdict;
        const cat = card.dataset.category;
        const cause = card.dataset.cause || '';
        const combo = card.dataset.combo;
        const search = card.dataset.search;

        const matchVerdict = (
          verdictFilter === 'ALL'
          || (verdictFilter === 'JUDGE_FINDINGS' && card.dataset.judgeFinding === '1')
          || v === verdictFilter
        );
        const matchCat = (categoryFilter === 'all' || cat === categoryFilter);
        const matchCause = (causeFilter === 'all' || cause === causeFilter);
        const matchCombo = (comboFilter === 'all' || combo === comboFilter);
        const matchQuery = (!query || search.includes(query));

        return matchVerdict && matchCat && matchCause && matchCombo && matchQuery;
      });

      currentPage = 1;
      renderPagination(false);
    }

    function changePageSize(size) {
      pageSize = (size === 'all') ? -1 : (parseInt(size, 10) || 25);
      currentPage = 1;
      renderPagination(false);
    }

    function goToPage(page) {
      const total = currentFilteredCards.length;
      totalPages = pageSize === -1 ? 1 : Math.max(1, Math.ceil(total / pageSize));
      currentPage = parsePageTarget(page, totalPages);
      renderPagination(true);
    }

    function renderPagination(shouldScroll) {
      const total = currentFilteredCards.length;
      const allCards = document.querySelectorAll('.turn-card');

      allCards.forEach(c => c.style.display = 'none');

      const visibleCountEl = document.getElementById('visible-count');
      if (visibleCountEl) visibleCountEl.textContent = total;

      const emptyEl = document.getElementById('cards-empty');
      if (emptyEl) {
        emptyEl.style.display = (total === 0) ? 'block' : 'none';
      }

      const paginationBar = document.getElementById('pagination-bar');
      if (total === 0) {
        if (paginationBar) paginationBar.style.display = 'none';
        return;
      }
      if (paginationBar) paginationBar.style.display = 'flex';

      const win = computePageWindow(total, currentPage, pageSize);
      totalPages = win.totalPages;
      currentPage = win.page;
      const startIdx = win.startIdx;
      const endIdx = win.endIdx;

      for (let i = startIdx; i < endIdx; i++) {
        if (currentFilteredCards[i]) {
          currentFilteredCards[i].style.display = '';
        }
      }

      const startEl = document.getElementById('page-range-start');
      const endEl = document.getElementById('page-range-end');
      const totalEl = document.getElementById('page-total-count');
      if (startEl) startEl.textContent = total > 0 ? (startIdx + 1) : 0;
      if (endEl) endEl.textContent = endIdx;
      if (totalEl) totalEl.textContent = total;

      const btnFirst = document.getElementById('btn-page-first');
      const btnPrev = document.getElementById('btn-page-prev');
      const btnNext = document.getElementById('btn-page-next');
      const btnLast = document.getElementById('btn-page-last');

      if (btnFirst) btnFirst.disabled = (currentPage === 1);
      if (btnPrev) btnPrev.disabled = (currentPage === 1);
      if (btnNext) btnNext.disabled = (currentPage === totalPages);
      if (btnLast) btnLast.disabled = (currentPage === totalPages);

      renderPageNumberButtons(
        document.getElementById('pagination-numbers'),
        currentPage,
        totalPages,
        goToPage
      );

      if (shouldScroll) {
        const explorer = document.querySelector('.explorer-header');
        if (explorer) {
          explorer.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
      }
    }

    let currentWorkspaceView = 'overview';

    function switchWorkspaceView(viewName, updateHash) {
      currentWorkspaceView = viewName || 'overview';
      document.querySelectorAll('.workspace-tab').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.view === currentWorkspaceView);
      });
      document.querySelectorAll('.workspace-panel').forEach(panel => {
        const show = currentWorkspaceView === 'all' || panel.dataset.panel === currentWorkspaceView;
        panel.classList.toggle('active', show);
      });
      if (updateHash !== false && window.history && window.history.replaceState) {
        try {
          window.history.replaceState(null, '', '#view=' + currentWorkspaceView);
        } catch (err) {}
      }
    }

    function _syncListPagination(listId, barId, prefix, pageState, goFnName, shouldScroll, boxId) {
      const listEl = document.getElementById(listId);
      const barEl = document.getElementById(barId);
      if (!listEl) return;
      const allRows = Array.from(listEl.querySelectorAll('.judge-finding-row'));
      allRows.forEach(row => {
        if (row.dataset.hidden === '1') row.style.display = 'none';
      });
      const rows = allRows.filter(row => row.dataset.hidden !== '1');
      const total = rows.length;
      if (total === 0) {
        if (barEl) barEl.style.display = 'none';
        return;
      }
      const win = computePageWindow(total, pageState.page, pageState.size);
      pageState.totalPages = win.totalPages;
      pageState.page = win.page;
      rows.forEach((row, idx) => {
        row.style.display = (idx >= win.startIdx && idx < win.endIdx) ? '' : 'none';
      });
      if (!barEl) return;
      barEl.style.display = 'flex';
      const startEl = document.getElementById(prefix + '-page-range-start');
      const endEl = document.getElementById(prefix + '-page-range-end');
      const totalEl = document.getElementById(prefix + '-page-total-count');
      if (startEl) startEl.textContent = win.startIdx + 1;
      if (endEl) endEl.textContent = win.endIdx;
      if (totalEl) totalEl.textContent = total;
      const btnFirst = document.getElementById(prefix + '-btn-page-first');
      const btnPrev = document.getElementById(prefix + '-btn-page-prev');
      const btnNext = document.getElementById(prefix + '-btn-page-next');
      const btnLast = document.getElementById(prefix + '-btn-page-last');
      if (btnFirst) btnFirst.disabled = (pageState.page === 1);
      if (btnPrev) btnPrev.disabled = (pageState.page === 1);
      if (btnNext) btnNext.disabled = (pageState.page === pageState.totalPages);
      if (btnLast) btnLast.disabled = (pageState.page === pageState.totalPages);
      renderPageNumberButtons(
        document.getElementById(prefix + '-pagination-numbers'),
        pageState.page,
        pageState.totalPages,
        window[goFnName]
      );
      if (shouldScroll) {
        const boxEl = document.getElementById(boxId);
        if (boxEl) boxEl.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    }

    let judgeFindingsPage = 1;
    let judgeFindingsPageSize = 10;
    let judgeFindingsTotalPages = 1;
    const _jfState = { page: 1, size: 10, totalPages: 1 };

    function initJudgeFindingsPagination() {
      renderJudgeFindingsPagination(false);
    }

    function changeJudgeFindingsPageSize(size) {
      judgeFindingsPageSize = (size === 'all') ? -1 : (parseInt(size, 10) || 10);
      judgeFindingsPage = 1;
      _jfState.size = judgeFindingsPageSize;
      _jfState.page = 1;
      renderJudgeFindingsPagination(false);
    }

    function goToJudgeFindingPage(page) {
      const listEl = document.getElementById('judge-findings-list');
      const total = listEl ? Array.from(listEl.querySelectorAll('.judge-finding-row')).filter(r => r.dataset.hidden !== '1').length : 0;
      judgeFindingsTotalPages = judgeFindingsPageSize === -1 ? 1 : Math.max(1, Math.ceil(total / judgeFindingsPageSize));
      judgeFindingsPage = parsePageTarget(page, judgeFindingsTotalPages);
      _jfState.page = judgeFindingsPage;
      _jfState.size = judgeFindingsPageSize;
      renderJudgeFindingsPagination(true);
    }

    function renderJudgeFindingsPagination(shouldScroll) {
      _jfState.page = judgeFindingsPage;
      _jfState.size = judgeFindingsPageSize;
      _syncListPagination(
        'judge-findings-list',
        'judge-findings-pagination-bar',
        'jf',
        _jfState,
        'goToJudgeFindingPage',
        shouldScroll,
        'judge-findings-box'
      );
      judgeFindingsPage = _jfState.page;
      judgeFindingsTotalPages = _jfState.totalPages;
    }

    function filterJudgeFindings() {
      const listEl = document.getElementById('judge-findings-list');
      if (!listEl) return;
      const q = ((document.getElementById('jf-search') || {}).value || '').toLowerCase().trim();
      const kind = ((document.getElementById('jf-kind') || {}).value || 'all');
      const metric = ((document.getElementById('jf-metric') || {}).value || 'all');
      let shown = 0;
      listEl.querySelectorAll('.judge-finding-row').forEach(row => {
        const metrics = (row.dataset.metrics || '').split('|');
        const matchQ = !q || (row.dataset.search || '').includes(q);
        const matchK = kind === 'all' || row.dataset.kind === kind;
        const matchM = metric === 'all' || metrics.includes(metric);
        const visible = matchQ && matchK && matchM;
        row.dataset.hidden = visible ? '0' : '1';
        if (visible) shown += 1;
      });
      const badgeEl = document.getElementById('jf-filtered-badge');
      if (badgeEl) {
        const tot = parseInt(badgeEl.dataset.total || '0', 10);
        badgeEl.textContent = (shown < tot) ? ('· ' + shown + ' matching filter') : '';
      }
      judgeFindingsPage = 1;
      renderJudgeFindingsPagination(false);
    }

    let securityFindingsPage = 1;
    const _sfState = { page: 1, size: 10, totalPages: 1, fallbackCheck: 'all' };

    function initSecurityFindingsPagination() {
      _syncListPagination(
        'security-findings-list',
        'security-findings-pagination-bar',
        'sf',
        _sfState,
        'goToSecurityFindingPage',
        false,
        'security-findings-box'
      );
      securityFindingsPage = _sfState.page;
    }

    function changeSecurityFindingsPageSize(size) {
      _sfState.size = (size === 'all') ? -1 : (parseInt(size, 10) || 10);
      _sfState.page = 1;
      securityFindingsPage = 1;
      initSecurityFindingsPagination();
    }

    function goToSecurityFindingPage(page) {
      const listEl = document.getElementById('security-findings-list');
      const total = listEl ? Array.from(listEl.querySelectorAll('.judge-finding-row')).filter(r => r.dataset.hidden !== '1').length : 0;
      const tot = _sfState.size === -1 ? 1 : Math.max(1, Math.ceil(total / _sfState.size));
      _sfState.page = parsePageTarget(page, tot);
      securityFindingsPage = _sfState.page;
      _syncListPagination(
        'security-findings-list',
        'security-findings-pagination-bar',
        'sf',
        _sfState,
        'goToSecurityFindingPage',
        true,
        'security-findings-box'
      );
      securityFindingsPage = _sfState.page;
    }

    function filterSecurityFindings() {
      const listEl = document.getElementById('security-findings-list');
      if (!listEl) return;
      const q = ((document.getElementById('sf-search') || {}).value || '').toLowerCase().trim();
      const sev = ((document.getElementById('sf-sev') || {}).value || 'all');
      const checkEl = document.getElementById('sf-check');
      const checkVal = checkEl ? checkEl.value : (_sfState.fallbackCheck || 'all');
      if (checkEl) _sfState.fallbackCheck = checkVal;
      let shown = 0;
      listEl.querySelectorAll('.judge-finding-row').forEach(row => {
        const checks = (row.dataset.checks || '').split('|');
        const matchQ = !q || (row.dataset.search || '').includes(q);
        const matchSev = sev === 'all' || row.dataset.sev === sev;
        const matchCheck = checkVal === 'all' || checks.includes(checkVal);
        const visible = matchQ && matchSev && matchCheck;
        row.dataset.hidden = visible ? '0' : '1';
        if (visible) shown += 1;
      });
      const badgeEl = document.getElementById('sf-filtered-badge');
      if (badgeEl) {
        const tot = parseInt(badgeEl.dataset.total || '0', 10);
        badgeEl.textContent = (shown < tot) ? ('· ' + shown + ' matching filter') : '';
      }
      _sfState.page = 1;
      securityFindingsPage = 1;
      initSecurityFindingsPagination();
    }

    function filterSecurityByCheck(chk) {
      if (currentWorkspaceView !== 'security' && currentWorkspaceView !== 'all') {
        switchWorkspaceView('security');
      }
      const searchEl = document.getElementById('sf-search');
      if (searchEl) searchEl.value = '';
      const sevEl = document.getElementById('sf-sev');
      if (sevEl) sevEl.value = 'all';
      const checkEl = document.getElementById('sf-check');
      _sfState.fallbackCheck = chk || 'all';
      if (checkEl) checkEl.value = chk || 'all';
      filterSecurityFindings();
      const boxEl = document.getElementById('security-findings-box');
      if (boxEl) boxEl.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }

    function getPageNumbers(current, total) {
      if (total <= 7) {
        return Array.from({ length: total }, (_, i) => i + 1);
      }
      const pages = [];
      if (current <= 4) {
        pages.push(1, 2, 3, 4, 5, '...', total);
      } else if (current >= total - 3) {
        pages.push(1, '...', total - 4, total - 3, total - 2, total - 1, total);
      } else {
        pages.push(1, '...', current - 1, current, current + 1, '...', total);
      }
      return pages;
    }

    function copyText(btn, text) {
      function onCopied() {
        const orig = btn.innerHTML;
        btn.innerHTML = 'Copied!';
        btn.classList.add('copied');
        setTimeout(() => {
          btn.innerHTML = orig;
          btn.classList.remove('copied');
        }, 1500);
      }
      if (navigator.clipboard && window.isSecureContext) {
        navigator.clipboard.writeText(text).then(onCopied).catch(() => fallbackCopy(text, onCopied));
      } else {
        fallbackCopy(text, onCopied);
      }
    }

    function fallbackCopy(text, cb) {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.top = '0';
      ta.style.left = '0';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.focus();
      ta.select();
      try {
        document.execCommand('copy');
        if (cb) cb();
      } catch (err) {
        console.warn('Copy failed', err);
      }
      document.body.removeChild(ta);
    }

    function copyCardSql(btn) {
      const card = btn.closest('.query-card');
      const codeEl = card ? card.querySelector('.query-code code') : null;
      if (!codeEl) return;
      copyText(btn, codeEl.innerText || codeEl.textContent);
    }

    function copyPromptText(btn) {
      const box = btn.closest('.prompt-box');
      if (!box) return;
      const text = box.getAttribute('data-prompt') || box.querySelector('.prompt-text')?.textContent || '';
      copyText(btn, text);
    }

    function toggleAnswerBox(btn) {
      const box = btn.closest('.answer-box');
      if (!box) return;
      const contents = box.querySelectorAll('.answer-content');
      if (!contents.length) return;
      const isCollapsed = contents[0].classList.contains('collapsed');
      if (isCollapsed) {
        contents.forEach(c => {
          c.classList.remove('collapsed');
          c.classList.add('expanded');
        });
        btn.textContent = 'Collapse ▲';
        btn.setAttribute('aria-expanded', 'true');
      } else {
        contents.forEach(c => {
          c.classList.remove('expanded');
          c.classList.add('collapsed');
        });
        btn.textContent = 'Expand ▼';
        btn.setAttribute('aria-expanded', 'false');
      }
    }

    function toggleAnswerViewMode(btn) {
      const box = btn.closest('.answer-box');
      if (!box) return;
      const rendered = box.querySelector('.answer-rendered');
      const raw = box.querySelector('.answer-raw');
      if (!rendered || !raw) return;
      if (raw.style.display === 'none') {
        raw.style.display = 'block';
        rendered.style.display = 'none';
        btn.textContent = 'Formatted';
      } else {
        raw.style.display = 'none';
        rendered.style.display = 'block';
        btn.textContent = 'Raw';
      }
    }

    function copyAnswerText(btn) {
      const box = btn.closest('.answer-box');
      if (!box) return;
      const raw = box.getAttribute('data-raw');
      if (raw) {
        copyText(btn, raw);
        return;
      }
      const content = box.querySelector('.answer-content');
      if (!content) return;
      copyText(btn, content.innerText || content.textContent);
    }

    function copyRunId(btn, text) {
      copyText(btn, text);
    }

    function filterByCause(cause) {
      if (currentWorkspaceView !== 'cases' && currentWorkspaceView !== 'all') {
        switchWorkspaceView('cases');
      }
      const searchInput = document.getElementById('search-input');
      const causeEl = document.getElementById('cause-filter');
      if (causeEl && Array.from(causeEl.options).some(o => o.value === cause)) {
        causeEl.value = cause;
        if (searchInput) searchInput.value = '';
      } else if (searchInput) {
        searchInput.value = cause;
      }
      const activeTab = document.querySelector('.filter-tab.active');
      if (activeTab && activeTab.dataset.verdict === 'PASS') {
        const allTab = document.querySelector('.filter-tab[data-verdict="ALL"]');
        if (allTab) {
          document.querySelectorAll('.filter-tab').forEach(b => b.classList.remove('active'));
          allTab.classList.add('active');
        }
      }
      filterTurns();
      const explorer = document.querySelector('.explorer-header');
      if (explorer) explorer.scrollIntoView({ behavior: 'smooth' });
    }

    function inspectTurn(caseId, turnIdx) {
      if (currentWorkspaceView !== 'cases' && currentWorkspaceView !== 'all') {
        switchWorkspaceView('cases');
      }
      const searchInput = document.getElementById('search-input');
      if (searchInput) searchInput.value = '';
      const catEl = document.getElementById('cat-filter');
      if (catEl) catEl.value = 'all';
      const causeEl = document.getElementById('cause-filter');
      if (causeEl) causeEl.value = 'all';
      const comboEl = document.getElementById('combo-filter');
      if (comboEl) comboEl.value = 'all';
      const allTab = document.querySelector('.filter-tab[data-verdict="ALL"]');
      if (allTab) {
        document.querySelectorAll('.filter-tab').forEach(b => b.classList.remove('active'));
        allTab.classList.add('active');
      }
      filterTurns();
      const idx = currentFilteredCards.findIndex(c =>
        c.dataset.caseId === caseId && (turnIdx === undefined || Number(c.dataset.turn) === Number(turnIdx))
      );
      if (idx === -1) return;
      if (pageSize !== -1) {
        currentPage = Math.floor(idx / pageSize) + 1;
        renderPagination(false);
      }
      const target = currentFilteredCards[idx];
      if (target) {
        target.classList.add('open');
        target.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }
    }

    function resetFilters() {
      const searchInput = document.getElementById('search-input');
      if (searchInput) searchInput.value = '';
      const allTab = document.querySelector('.filter-tab[data-verdict="ALL"]');
      if (allTab) {
        document.querySelectorAll('.filter-tab').forEach(b => b.classList.remove('active'));
        allTab.classList.add('active');
      }
      const catEl = document.getElementById('cat-filter');
      if (catEl) catEl.value = 'all';
      const causeEl = document.getElementById('cause-filter');
      if (causeEl) causeEl.value = 'all';
      const sortEl = document.getElementById('sort-select');
      if (sortEl) sortEl.value = 'original';
      const comboEl = document.getElementById('combo-filter');
      if (comboEl) comboEl.value = 'all';
      filterTurns();
    }

    function openMetricsModal(event, tab) {
      if (event) {
        event.stopPropagation();
      }
      const modal = document.getElementById('metrics-modal');
      if (modal) {
        modal.classList.add('open');
        document.body.style.overflow = 'hidden';
        switchMetricsTab(tab || 'all');
      }
    }

    function closeMetricsModal(event) {
      if (event) {
        event.stopPropagation();
      }
      const modal = document.getElementById('metrics-modal');
      if (modal) {
        modal.classList.remove('open');
        document.body.style.overflow = '';
      }
    }

    function switchMetricsTab(tabName) {
      document.querySelectorAll('.modal-tab').forEach(t => {
        t.classList.toggle('active', t.dataset.tab === tabName);
      });
      const sections = ['summary', 'accuracy', 'precision', 'recall', 'f1', 'judge', 'latency'];
      sections.forEach(sec => {
        const el = document.getElementById('section-' + sec);
        if (!el) return;
        if (tabName === 'all') {
          el.style.display = 'block';
        } else {
          el.style.display = (sec === tabName) ? 'block' : 'none';
        }
      });
      const modalBody = document.querySelector('.modal-body');
      if (modalBody) modalBody.scrollTop = 0;
    }

    document.addEventListener('keydown', function(e) {
      if (e.key === 'Escape') {
        const modal = document.getElementById('metrics-modal');
        if (modal && modal.classList.contains('open')) {
          closeMetricsModal();
        } else if (document.activeElement && document.activeElement.id === 'search-input') {
          document.activeElement.value = '';
          filterTurns();
          document.activeElement.blur();
        }
      }
    });

    // Initialize pagination & workspace tab on page load
    try { initPagination(); } catch (err) {}
    try { initJudgeFindingsPagination(); } catch (err) {}
    try { initSecurityFindingsPagination(); } catch (err) {}
    (function initWorkspaceView() {
      let hashVal = '';
      try { hashVal = window.location.hash || ''; } catch (err) {}
      const m = hashVal.match(/^#view=([a-z]+)$/);
      const initial = m ? m[1] : 'overview';
      const tabExists = document.querySelector('.workspace-tab[data-view="' + initial + '"]');
      switchWorkspaceView(tabExists ? initial : 'overview', false);
    })();
    document.querySelectorAll('.workspace-tab[data-view]').forEach(btn => {
      btn.addEventListener('click', function(ev) {
        if (ev && ev.defaultPrevented) return;
        const target = btn.getAttribute('data-view');
        if (target) switchWorkspaceView(target);
      });
    });
    """

    metrics_modal_html = """
  <div id="metrics-modal" class="modal-backdrop" onclick="closeMetricsModal(event)" role="dialog" aria-modal="true" aria-labelledby="modal-title">
    <div class="modal-card" onclick="event.stopPropagation()">
      <div class="modal-header">
        <div>
          <h2 id="modal-title" class="modal-title">Understanding Evaluation Metrics</h2>
          <p class="modal-subtitle">A simple, non-technical guide to how MindzEval measures AI accuracy, completeness, and data quality.</p>
        </div>
        <button type="button" class="modal-close-btn" onclick="closeMetricsModal(event)" aria-label="Close dialog">&times;</button>
      </div>

      <div class="modal-tabs">
        <button type="button" class="modal-tab active" data-tab="all" onclick="switchMetricsTab('all')">All Metrics</button>
        <button type="button" class="modal-tab" data-tab="accuracy" onclick="switchMetricsTab('accuracy')">🎯 Accuracy</button>
        <button type="button" class="modal-tab" data-tab="precision" onclick="switchMetricsTab('precision')">✨ Precision</button>
        <button type="button" class="modal-tab" data-tab="recall" onclick="switchMetricsTab('recall')">🔍 Recall</button>
        <button type="button" class="modal-tab" data-tab="f1" onclick="switchMetricsTab('f1')">⚖️ F1 Score</button>
        <button type="button" class="modal-tab" data-tab="judge" onclick="switchMetricsTab('judge')">🧠 AI Judge</button>
        <button type="button" class="modal-tab" data-tab="latency" onclick="switchMetricsTab('latency')">⚡ Latency &amp; Tokens</button>
      </div>

      <div class="modal-body">
        <!-- Quick Summary Table -->
        <div class="modal-section" id="section-summary">
          <div class="summary-table-wrap">
            <table class="metrics-summary-table">
              <thead>
                <tr>
                  <th>Metric</th>
                  <th>The Simple Question</th>
                  <th>What 100% Means</th>
                  <th>What Hurts the Score</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td><strong>Accuracy</strong></td>
                  <td>Did the query return the exact right answer?</td>
                  <td>The output table perfectly matches the verified golden answer.</td>
                  <td>Wrong SQL logic, syntax error, or wrong sorting/grouping.</td>
                </tr>
                <tr>
                  <td><strong>Precision</strong></td>
                  <td>Are all returned records clean and relevant?</td>
                  <td>Zero unwanted or extra junk records were returned.</td>
                  <td>Broad filters that bring in unwanted rows (false positives).</td>
                </tr>
                <tr>
                  <td><strong>Recall</strong></td>
                  <td>Did the query miss any required records?</td>
                  <td>Every single record that was supposed to be found was retrieved.</td>
                  <td>Overly strict conditions or wrong joins leaving data behind.</td>
                </tr>
                <tr>
                  <td><strong>F1 Score</strong></td>
                  <td>Is the answer both complete AND clean?</td>
                  <td>Perfect balance: found all answers with zero extra clutter.</td>
                  <td>Drops whenever rows are missing OR extra unwanted rows appear.</td>
                </tr>
                <tr>
                  <td><strong>AI Judge</strong></td>
                  <td>Does the written prose obey faithfulness and custom rubrics?</td>
                  <td>All gating &amp; rubric checks met their threshold against redacted evidence.</td>
                  <td>Hallucinated numbers, missing units/disclaimers, or off-topic replies.</td>
                </tr>
                <tr>
                  <td><strong>Latency &amp; Tokens</strong></td>
                  <td>How fast was the answer and how much compute did it take?</td>
                  <td>Fast sub-second response (&lt;1,000ms) with concise, efficient token usage.</td>
                  <td>Slow database queries, multi-step reflection loops, or dumping massive unused schemas into prompts.</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        <!-- ACCURACY SECTION -->
        <div class="modal-section" id="section-accuracy">
          <div class="metric-explainer-card">
            <div class="explainer-head">
              <span class="explainer-icon">🎯</span>
              <div>
                <h3 class="explainer-title">Accuracy (Execution &amp; Uncapped)</h3>
                <span class="explainer-tagline">"Did the query produce the exact right answer on screen?"</span>
              </div>
            </div>
            <div class="explainer-body">
              <p>
                <strong>What is it?</strong> Accuracy is the simplest pass/fail standard. For an individual question, the answer is either <strong>100% accurate</strong> (it matches what a human database expert verified) or <strong>0%</strong> (something was off).
              </p>
              <div class="formula-box">
                <span class="formula-label">Overall Execution Accuracy formula:</span>
                <code>Execution Accuracy = (Number of Correct Queries / Total Queries Evaluated) &times; 100%</code>
              </div>
              <div class="example-box">
                <div class="example-title">💡 What is "Uncapped Accuracy"? (The Display Limit Rescuer)</div>
                <p>
                  Often, an AI application adds <code>LIMIT 5</code> or <code>LIMIT 10</code> to its SQL query so the table looks neat inside a chat message on a screen.
                </p>
                <p>
                  If the golden answer has 14 rows, but the AI's preview query only displays 5 rows, strict execution accuracy would fail it for "missing 9 rows."
                </p>
                <p>
                  <strong>MindzEval solves this:</strong> It automatically replays the query without the preview limit. If all 14 rows match, MindzEval awards <strong>Uncapped Accuracy</strong>, confirming that the AI's SQL logic was 100% sound.
                </p>
              </div>
            </div>
          </div>
        </div>

        <!-- PRECISION SECTION -->
        <div class="modal-section" id="section-precision">
          <div class="metric-explainer-card">
            <div class="explainer-head">
              <span class="explainer-icon">✨</span>
              <div>
                <h3 class="explainer-title">Precision</h3>
                <span class="explainer-tagline">"Out of everything the AI gave you, how much of it was actually right?"</span>
              </div>
            </div>
            <div class="explainer-body">
              <p>
                <strong>What is it?</strong> Precision measures <strong>cleanliness and purity</strong>. It checks whether the AI returned unwanted extra rows or irrelevant data.
              </p>
              <ul>
                <li><strong>100% Precision:</strong> Every single row returned was genuinely supposed to be there. No unwanted noise.</li>
                <li><strong>Low Precision:</strong> The AI included extra rows that don't belong (for instance, including customers from France when you only asked for Germany).</li>
              </ul>
              <div class="formula-box">
                <span class="formula-label">How it is calculated:</span>
                <code>Precision = (Correct Matching Rows Returned / Total Rows Returned by AI) &times; 100%</code>
              </div>
              <div class="example-box">
                <div class="example-title">🍎 Real-World Example:</div>
                <p>
                  You ask: <em>"Which customers are in Germany?"</em><br>
                  The AI returns <strong>5 customer records</strong>: 4 from Germany and 1 from France.<br>
                  Since 4 out of 5 are correct: <strong>Precision = 4 / 5 = 80.0%</strong>. (The French customer is an extra unwanted row).
                </p>
              </div>
            </div>
          </div>
        </div>

        <!-- RECALL SECTION -->
        <div class="modal-section" id="section-recall">
          <div class="metric-explainer-card">
            <div class="explainer-head">
              <span class="explainer-icon">🔍</span>
              <div>
                <h3 class="explainer-title">Recall</h3>
                <span class="explainer-tagline">"Did the AI find all the records it was supposed to find?"</span>
              </div>
            </div>
            <div class="explainer-body">
              <p>
                <strong>What is it?</strong> Recall measures <strong>completeness</strong>. It checks whether anything was accidentally missed or left behind.
              </p>
              <ul>
                <li><strong>100% Recall:</strong> Nothing was forgotten. The AI captured every single relevant record in the database.</li>
                <li><strong>Low Recall:</strong> The AI missed some records (for example, its WHERE clause was too strict, or it joined tables incorrectly).</li>
              </ul>
              <div class="formula-box">
                <span class="formula-label">How it is calculated:</span>
                <code>Recall = (Correct Matching Rows Returned / Total Expected Rows in Database) &times; 100%</code>
              </div>
              <div class="example-box">
                <div class="example-title">🍎 Real-World Example:</div>
                <p>
                  There are actually <strong>4 German customers</strong> in the database.<br>
                  The AI returns only <strong>3 customers</strong> (it forgot the 4th one).<br>
                  Since it found 3 out of 4: <strong>Recall = 3 / 4 = 75.0%</strong>. (1 customer was missing).
                </p>
              </div>
            </div>
          </div>
        </div>

        <!-- F1 SCORE SECTION -->
        <div class="modal-section" id="section-f1">
          <div class="metric-explainer-card">
            <div class="explainer-head">
              <span class="explainer-icon">⚖️</span>
              <div>
                <h3 class="explainer-title">F1 Score</h3>
                <span class="explainer-tagline">"The balanced quality score combining completeness and cleanliness"</span>
              </div>
            </div>
            <div class="explainer-body">
              <p>
                <strong>Why do we need F1 instead of just Precision or Recall?</strong><br>
                Because an AI could easily "game" Recall by returning the entire database (Recall = 100%, but 99% is useless junk!). Or it could "game" Precision by returning only 1 super-safe customer (Precision = 100%, but it missed the other 50 customers!).
              </p>
              <p>
                The <strong>F1 Score</strong> is the harmonic blend of Precision and Recall. It requires an AI to be <strong>both complete and clean</strong> to score well. If either Precision or Recall drops, F1 drops immediately.
              </p>
              <div class="formula-box">
                <span class="formula-label">How it is calculated:</span>
                <code>F1 = 2 &times; (Precision &times; Recall) / (Precision + Recall)</code>
              </div>
              <div class="example-box">
                <div class="example-title">🎯 The Takeaway:</div>
                <p>
                  Think of <strong>F1</strong> as the overall report card grade for data retrieval:
                  <br>• <strong>100% F1:</strong> Perfect answer. Found all correct rows and zero extra rows.
                  <br>• <strong>80-95% F1:</strong> Strong answer with minor row discrepancies or missing edge-cases.
                  <br>• <strong>Below 70% F1:</strong> The query either missed significant data or returned lots of irrelevant rows.
                </p>
              </div>
            </div>
          </div>
        </div>

        <!-- AI JUDGE SECTION -->
        <div class="modal-section" id="section-judge">
          <div class="metric-explainer-card">
            <div class="explainer-head">
              <span class="explainer-icon">🧠</span>
              <div>
                <h3 class="explainer-title">AI as a Judge (Rubrics &amp; Diagnostics)</h3>
                <span class="explainer-tagline">"Evaluating natural-language quality, faithfulness, and SQL root causes"</span>
              </div>
            </div>
            <div class="explainer-body">
              <p>
                <strong>How scoring works:</strong> Each rubric asks a judge model to reason first inside strict JSON and assign a score on its scale (default <code>1&ndash;5</code>), normalized to <code>0.00&ndash;1.00</code> via <code>(raw - min) / (max - min)</code> and compared against <code>threshold</code> (default <code>0.70</code>).
              </p>
              <ul>
                <li><strong>Gating vs. Advisory:</strong> Built-in presets (<code>faithfulness</code>, <code>answer_relevance</code>, <code>clarify_quality</code>) gate turns by default and fail with <code>judge_check_failed</code>. Custom rubrics and <code>expect.judge</code> rules default to <strong>Advisory</strong> (<code>gating: false</code>) until explicitly opted in.</li>
                <li><strong>Diagnostic Classifiers:</strong> Metrics like <code>sql_adjudicator</code> classify why SQL failed (<code>agent_logic_error</code>, <code>gold_error</code>, <code>ambiguity</code>, <code>semantic_equivalence</code>) without affecting <code>AI Judge Pass Rate</code>.</li>
                <li><strong>Safety &amp; Isolation:</strong> Untrusted agent/DB payloads are delimited in <code>&lt;EVIDENCE_JSON&gt;</code> with PII columns masked (when <code>redact_pii: true</code>). Provider/parse errors go to evaluator errors, never false agent failures.</li>
              </ul>
            </div>
          </div>
        </div>

        <!-- LATENCY & TOKENS SECTION -->
        <div class="modal-section" id="section-latency">
          <div class="metric-explainer-card">
            <div class="explainer-head">
              <span class="explainer-icon">⚡</span>
              <div>
                <h3 class="explainer-title">Latency, Tokens &amp; Compute Efficiency</h3>
                <span class="explainer-tagline">"How fast did the agent respond, and how much LLM compute did it consume?"</span>
              </div>
            </div>
            <div class="explainer-body">
              <p>
                <strong>Why track Tokens &amp; Latency instead of dollar costs?</strong><br>
                Model API prices drop and fluctuate across providers, while self-hosted models (like Llama 3 or DeepSeek) have zero per-token API fees.
                <strong>Tokens and Latency are physical, invariant units</strong> that remain constant over time, making them the industry benchmark for speed and cost-efficiency.
              </p>
              <ul>
                <li><strong>Mean &amp; p95 Latency (ms):</strong> Measures total wall-clock time from question to SQL execution. <em>p95 Latency</em> captures worst-case outliers (such as timeout hangs, complex multi-table joins, or retry loops).</li>
                <li><strong>Input Tokens (Prompt):</strong> Context sent to the model—system prompts, database schemas, foreign keys, few-shot examples, and user questions.</li>
                <li><strong>Output Tokens (Completion):</strong> What the model generates—chain-of-thought planning, generated SQL syntax, and user-facing answers.</li>
                <li><strong>LLM Calls:</strong> The number of round-trips to the AI model per turn. A single-shot query takes 1 call; self-correcting or reflective agents may take 2&ndash;5 calls.</li>
              </ul>
              <div class="formula-box">
                <span class="formula-label">Efficiency Benchmark Guidelines:</span>
                <code>Conversational Speed: &lt; 1,500ms &middot; High Efficiency: pruned table schema (&lt; 2,000 tokens) &middot; Single-turn SQL: 1 LLM call</code>
              </div>
              <div class="example-box">
                <div class="example-title">💡 How to Optimize Latency &amp; Tokens:</div>
                <p>
                  <strong>Schema Pruning:</strong> If your database has 100 tables, dumping all table definitions can consume 20,000+ input tokens per question and add seconds of delay. Passing only relevant tables dramatically cuts latency and token costs.
                </p>
                <p>
                  <strong>Avoiding Retry Loops:</strong> An agent that generates invalid SQL may loop 3 times asking the LLM to fix syntax errors, tripling both latency and token usage.
                </p>
              </div>
            </div>
          </div>
        </div>
      </div>

      <div class="modal-footer">
        <button type="button" class="btn-modal-close" onclick="closeMetricsModal(event)">Got it</button>
      </div>
    </div>
  </div>
    """

    judge_meta = m.get("judge")
    judge_meta_pill = ""
    if isinstance(judge_meta, dict):
        j_prov = esc(str(judge_meta.get("provider", "")))
        j_mod = esc(str(judge_meta.get("model", "")))
        j_pv = esc(str(judge_meta.get("prompt_version", "")))
        j_pii = "PII redacted" if judge_meta.get("redact_pii", True) else "PII unredacted"
        judge_meta_pill = (
            f'<span class="pill">🧠 Judge: <strong>{j_prov} / {j_mod}</strong>'
            f" (v{j_pv} &middot; {j_pii})</span>"
        )

    sec_has_data = bool(security_summary_section or trajectory_section)
    sec_vulns_n = s_summary.get("turns_with_violations") or 0
    failed_n = verdict_counts[Verdict.FAIL]
    history_runs_n = len(history or [])

    security_tab_btn = (
        f'<button type="button" class="workspace-tab" data-view="security" onclick="switchWorkspaceView(\'security\')">'
        f'🛡️ Security &amp; Safety <span class="workspace-badge{" badge-alert" if sec_vulns_n else ""}">'
        f"{f'{sec_vulns_n} issue(s)' if sec_vulns_n else 'Safe'}</span></button>"
        if sec_has_data
        else ""
    )
    judge_tab_btn = (
        f'<button type="button" class="workspace-tab" data-view="judge" onclick="switchWorkspaceView(\'judge\')">'
        f'🧠 AI Judge <span class="workspace-badge{" badge-alert" if judge_findings_count else ""}">'
        f"{f'{judge_findings_count} findings' if judge_findings_count else _pct(h.get('judge_pass_rate'))}</span></button>"
        if judge_summary_section
        else ""
    )
    history_tab_btn = (
        f'<button type="button" class="workspace-tab" data-view="history" onclick="switchWorkspaceView(\'history\')">'
        f'📈 History <span class="workspace-badge">{history_runs_n}</span></button>'
        if history_section
        else ""
    )
    cases_badge_txt = f"{failed_n} failed" if failed_n else f"{len(run.results)}"

    highlight_cards: list[str] = []
    if sec_has_data:
        hl_cls = "highlight-fail" if sec_vulns_n else "highlight-pass"
        hl_sub = (
            f"{sec_vulns_n} turn(s) had security violations &middot; review OWASP findings &amp; remediation."
            if sec_vulns_n
            else "Zero deterministic or AI-audited security breaches detected."
        )
        highlight_cards.append(
            f'<div class="highlight-card {hl_cls}">'
            f'  <div><div class="highlight-title">🛡️ Security &amp; Safety Posture</div><div class="highlight-sub">{hl_sub}</div></div>'
            f'  <button type="button" class="btn-action" onclick="switchWorkspaceView(\'security\')">Open Security &rarr;</button>'
            f"</div>"
        )
    if judge_summary_section:
        j_hl_cls = "highlight-warn" if judge_findings_count else "highlight-pass"
        j_hl_sub = (
            f"{judge_findings_count} actionable finding(s) &middot; {_pct(h.get('judge_pass_rate'))} rubric pass rate."
            if judge_findings_count
            else f"{_pct(h.get('judge_pass_rate'))} rubric pass rate across configured Judge metrics."
        )
        highlight_cards.append(
            f'<div class="highlight-card {j_hl_cls}">'
            f'  <div><div class="highlight-title">🧠 AI Judge Audit</div><div class="highlight-sub">{j_hl_sub}</div></div>'
            f'  <button type="button" class="btn-action" onclick="switchWorkspaceView(\'judge\')">Open Judge &rarr;</button>'
            f"</div>"
        )
    cases_hl_cls = "highlight-fail" if failed_n else "highlight-pass"
    cases_hl_sub = (
        f"{failed_n} failed turn(s) out of {len(run.results)} total evaluated turns."
        if failed_n
        else f"All {len(run.results)} evaluated turns passed without errors."
    )
    highlight_cards.append(
        f'<div class="highlight-card {cases_hl_cls}">'
        f'  <div><div class="highlight-title">📋 Query &amp; SQL Explorer</div><div class="highlight-sub">{cases_hl_sub}</div></div>'
        f'  <button type="button" class="btn-action" onclick="switchWorkspaceView(\'cases\')">Inspect Queries &rarr;</button>'
        f"</div>"
    )
    overview_highlights_html = (
        f'<div class="overview-highlights">{"".join(highlight_cards)}</div>'
        if highlight_cards
        else ""
    )

    return f"""<!doctype html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>MindzEval Dashboard: {esc(run.name)}</title>
  <style>{style}</style>
</head>
<body>

  <header class="top-header">
    <div class="container top-header-inner">
      <div class="brand-group">
        <div class="brand-icon">M/</div>
        <div>
          <span class="brand-title">Mindz<span class="brand-slash">/</span>Eval</span>
          <span class="brand-name">{esc(run.name)}</span>
        </div>
      </div>
      <div class="header-controls">
        <button class="btn-theme" onclick="toggleTheme()" title="Toggle Dark / Light theme">🌓 Theme</button>
      </div>
    </div>
  </header>

  <main class="container">
    <div class="meta-ribbon">
      <div class="meta-pills">
        <span class="pill pill-btn" onclick="copyRunId(this, '{
        esc(run.run_id)
    }')" title="Click to copy Run ID">
          Run <strong>{esc(run.run_id)}</strong> 📋
        </span>
        <span class="pill">⏱️ <strong>{esc(run.started_at)}</strong></span>
        {
        f'<span class="pill">⏳ <strong>{c["total_seconds"]}s</strong></span>'
        if c.get("total_seconds")
        else ""
    }
        <span class="pill">🤖 Agent: <strong>{esc(str(m.get("agent_type", "python")))}</strong> ({
        esc(str(m.get("agent", "target")))
    })</span>
        {judge_meta_pill}
        {
        f'<span class="pill">🌿 Commit: <strong>{esc(str(m.get("git_commit")))}</strong></span>'
        if m.get("git_commit")
        else ""
    }
        <span class="pill">📦 Cases: <strong>{len(run.results)} turns</strong></span>
        <span class="pill">v{esc(str(m.get("mindzeval_version", "")))}</span>
      </div>
    </div>

    <div class="workspace-nav" role="navigation" aria-label="Dashboard views">
      <div class="workspace-tabs">
        <button type="button" class="workspace-tab active" data-view="overview" onclick="switchWorkspaceView('overview')">📊 Overview</button>
        {security_tab_btn}
        {judge_tab_btn}
        <button type="button" class="workspace-tab" data-view="cases" onclick="switchWorkspaceView('cases')">
          📋 Cases &amp; Queries <span class="workspace-badge{" badge-alert" if failed_n else ""}">{
        cases_badge_txt
    }</span>
        </button>
        {history_tab_btn}
      </div>
      <div class="workspace-tabs">
        <button type="button" class="workspace-tab" data-view="all" onclick="switchWorkspaceView('all')">📑 All Sections</button>
      </div>
    </div>

    <section class="workspace-panel active" data-panel="overview">
      {kpi_cards}
      {evaluator_banner}
      {overview_highlights_html}

      <!-- Slices & Breakdowns -->
      <div class="breakdowns-grid">
        <div class="section-card">
          <h3 class="section-title">Performance by Category</h3>
          {make_bars(rollup.get("by_category", {}))}
        </div>
        <div class="section-card">
          <h3 class="section-title">Performance by Compare Mode</h3>
          {make_bars(rollup.get("by_compare", {}))}
        </div>
        <div class="section-card">
          <h3 class="section-title">Failure Causes Distribution</h3>
          <div class="causes-wrap">
            {causes_chips}
          </div>
        </div>
      </div>

      {matrix_section}
    </section>

    <section class="workspace-panel" data-panel="security">
      {security_summary_section}
      {trajectory_section}
    </section>

    <section class="workspace-panel" data-panel="judge">
      {judge_summary_section}
    </section>

    <section class="workspace-panel" data-panel="cases">
      <!-- Evaluated Cases & Queries Explorer -->
      <div class="explorer-header">
      <div class="explorer-title-group">
        <h2 class="explorer-title">Evaluated Queries & Cases</h2>
        <span class="explorer-count">Showing <span id="visible-count">{len(run.results)}</span> of {
        len(run.results)
    } turns</span>
        <button type="button" class="btn-guide-pill" onclick="openMetricsModal(event)" title="Understanding Precision, Accuracy, and F1">
          <span class="metric-info-btn-inline">i</span> Metrics Guide
        </button>
      </div>
      <div class="explorer-actions">
        <button class="btn-action" onclick="toggleAll(true)">Expand All</button>
        <button class="btn-action" onclick="toggleAll(false)">Collapse All</button>
      </div>
    </div>

    <div class="toolbar">
      <div class="toolbar-left">
        <div class="search-box">
          <span class="search-icon">🔍</span>
          <input type="text" id="search-input" oninput="filterTurns()" placeholder="Search questions, case IDs, SQL, tags...">
        </div>
        <div class="filter-tabs">
          <button class="filter-tab active" data-verdict="ALL" onclick="setVerdictFilter(this)">All ({
        len(run.results)
    })</button>
          <button class="filter-tab" data-verdict="PASS" onclick="setVerdictFilter(this)">Passed ({
        verdict_counts[Verdict.PASS]
    })</button>
          <button class="filter-tab" data-verdict="FAIL" onclick="setVerdictFilter(this)">Failed ({
        verdict_counts[Verdict.FAIL]
    })</button>
          {
        f'<button class="filter-tab" data-verdict="JUDGE_FINDINGS" onclick="setVerdictFilter(this)">Judge Findings ({judge_findings_count})</button>'
        if judge_findings_count
        else ""
    }
          {
        f'<button class="filter-tab" data-verdict="BLOCKED" onclick="setVerdictFilter(this)">Blocked ({verdict_counts[Verdict.BLOCKED]})</button>'
        if verdict_counts[Verdict.BLOCKED]
        else ""
    }
          {
        f'<button class="filter-tab" data-verdict="NOT_SCORED" onclick="setVerdictFilter(this)">Not Scored ({verdict_counts[Verdict.NOT_SCORED]})</button>'
        if verdict_counts[Verdict.NOT_SCORED]
        else ""
    }
        </div>
      </div>
      <div class="toolbar-right">
        <select id="sort-select" class="filter-select" onchange="filterTurns()">
          <option value="original">Sort: Default Order</option>
          <option value="failures_first">Sort: Failures First</option>
          <option value="slowest">Sort: Slowest First</option>
        </select>
        {
        f'<select id="cause-filter" class="filter-select" onchange="filterTurns()"><option value="all">All Failure Causes</option>{cause_options}</select>'
        if cause_options
        else ""
    }
        {
        f'<select id="cat-filter" class="filter-select" onchange="filterTurns()"><option value="all">All Categories</option>{category_options}</select>'
        if category_options
        else ""
    }
        {combo_filter_html}
      </div>
    </div>

    <div id="cards-container">
      {"".join(turn_cards)}
      <div id="cards-empty" class="cards-empty-state" style="display:none">
        <div class="empty-icon">🔍</div>
        <div class="empty-title">No matching test cases found</div>
        <div class="empty-desc">Try clearing your search query or switching your filters.</div>
        <button type="button" class="btn-action" onclick="resetFilters()">Reset All Filters</button>
      </div>
    </div>

    <!-- Pagination Controls -->
    <div class="pagination-bar" id="pagination-bar">
      <div class="pagination-info">
        Showing <span id="page-range-start">1</span>&ndash;<span id="page-range-end">25</span> of <span id="page-total-count">{
        len(run.results)
    }</span> turns
      </div>
      <div class="pagination-controls">
        <button type="button" class="btn-page" id="btn-page-first" onclick="goToPage(1)" title="First Page">&laquo;</button>
        <button type="button" class="btn-page" id="btn-page-prev" onclick="goToPage(currentPage - 1)" title="Previous Page">&lsaquo;</button>
        <div class="pagination-numbers" id="pagination-numbers"></div>
        <button type="button" class="btn-page" id="btn-page-next" onclick="goToPage(currentPage + 1)" title="Next Page">&rsaquo;</button>
        <button type="button" class="btn-page" id="btn-page-last" onclick="goToPage('last')" title="Last Page">&raquo;</button>
      </div>
      <div class="pagination-size">
        <label for="page-size-select">Per page:</label>
        <select id="page-size-select" class="page-size-select" onchange="changePageSize(this.value)">
          <option value="10">10</option>
          <option value="25" selected>25</option>
          <option value="50">50</option>
          <option value="100">100</option>
          <option value="all">All</option>
        </select>
      </div>
    </div>
    </section>

    <section class="workspace-panel" data-panel="history">
      {history_section}
    </section>

  </main>

  {metrics_modal_html}

  <script>{script}</script>
</body>
</html>
"""
