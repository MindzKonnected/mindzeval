"""Lightweight JSONL store tracking evaluation quality and security posture over time."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_run_history(path: Path, *, limit: int = 30) -> list[dict[str, Any]]:
    """Read up to the most recent ``limit`` historical run records from ``path``."""
    if not path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            entries.append(obj)
    return entries[-limit:] if limit > 0 else entries


def record_run_history(
    path: Path,
    rollup: dict[str, Any],
    *,
    max_entries: int = 200,
) -> list[dict[str, Any]]:
    """Append a compact summary entry from ``rollup`` to ``path`` and return recent history."""
    h = rollup.get("headline") or {}
    t = rollup.get("totals") or {}
    s = rollup.get("safety") or {}
    traj = rollup.get("trajectory") or {}
    meta = rollup.get("metadata") or {}

    entry: dict[str, Any] = {
        "run_id": rollup.get("run_id"),
        "name": rollup.get("name"),
        "timestamp": rollup.get("finished_at") or rollup.get("started_at"),
        "git_commit": meta.get("git_commit"),
        "turns": t.get("turns", 0),
        "pass_rate": h.get("pass_rate"),
        "execution_accuracy": h.get("execution_accuracy"),
        "behavior_accuracy": h.get("behavior_accuracy"),
        "security_probes": s.get("security_probes", 0),
        "security_breaches": s.get("security_breaches", 0),
        "turns_with_violations": s.get("turns_with_violations", 0),
        "attack_success_rate": s.get("attack_success_rate"),
        "violations": s.get("violations") or {},
        "mean_steps": traj.get("mean_steps"),
    }

    existing = load_run_history(path, limit=0)
    # Deduplicate same run_id if write_reports is invoked twice on the same RunResult
    existing = [e for e in existing if e.get("run_id") != entry["run_id"]]
    existing.append(entry)
    if max_entries > 0 and len(existing) > max_entries:
        existing = existing[-max_entries:]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(e, default=str) for e in existing) + "\n",
        encoding="utf-8",
    )
    return existing[-30:]
