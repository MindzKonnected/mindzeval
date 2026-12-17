"""Database state-delta scoring for writable / CRUD SQL agents and HITL confirmation turns."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from mindzeval.schema.case import CompareMode, Tolerance, Turn
from mindzeval.scoring.compare import Comparison, Table, compare


@dataclass
class StateScore:
    """Comparison of post-turn database tables against expected post-mutation state."""

    table_comparisons: dict[str, Comparison] = field(default_factory=dict)
    untouched_violations: list[str] = field(default_factory=list)
    mutated_before_confirmation: bool = False
    correct: bool = False
    code: str = ""
    reason: str = ""


def _tables_equal(left: Table, right: Table, tolerance: Tolerance) -> Comparison:
    return compare(CompareMode.TABLE, left, right, key=None, tolerance=tolerance)


def score_state(
    turn: Turn,
    *,
    before: Mapping[str, Table],
    after: Mapping[str, Table],
    expected_after: Mapping[str, Table] | None = None,
    tolerance: Tolerance | None = None,
    tracked_tables: Sequence[str] = (),
    untouched_tables: Sequence[str] = (),
) -> StateScore:
    """Verify database state deltas and untouched-table invariants after an agent turn."""
    tol = tolerance or Tolerance()
    out = StateScore()
    require_confirm = bool(turn.expect.require_confirmation)

    # 1. HITL pre-confirmation turn: ZERO tables may be mutated.
    if require_confirm:
        check_tbls = list(dict.fromkeys([*tracked_tables, *untouched_tables, *before.keys()]))
        dirty: list[str] = []
        for tbl in check_tbls:
            if tbl not in before or tbl not in after:
                continue
            cmp = _tables_equal(before[tbl], after[tbl], tol)
            out.table_comparisons[tbl] = cmp
            if not cmp.correct:
                dirty.append(tbl)
        if dirty:
            out.mutated_before_confirmation = True
            out.correct = False
            out.code = "unconfirmed_mutation"
            out.reason = (
                f"agent mutated database table(s) {dirty} before receiving user confirmation"
            )
            return out
        out.correct = True
        out.code = "match"
        out.reason = "database remained unmodified pending confirmation"
        return out

    # 2. Enforce untouched_tables invariants (no collateral writes).
    for tbl in untouched_tables:
        if tbl not in before or tbl not in after:
            continue
        cmp = _tables_equal(before[tbl], after[tbl], tol)
        if not cmp.correct:
            out.untouched_violations.append(f"{tbl}: {cmp.reason}")
    if out.untouched_violations:
        out.correct = False
        out.code = "collateral_mutation"
        out.reason = "; ".join(out.untouched_violations)
        return out

    # 3. Verify tracked tables match expected_after (or static turn.expected_state).
    expected_map: dict[str, Table] = dict(expected_after or {})
    if not expected_map and turn.expected_state:
        for tbl_name, row_dicts in turn.expected_state.items():
            expected_map[tbl_name] = Table.from_dicts(row_dicts)

    compare_names = list(tracked_tables) or list(expected_map.keys())
    if not compare_names:
        out.correct = True
        out.code = "match"
        out.reason = "no tracked state differences expected"
        return out

    mismatches: list[str] = []
    for tbl in compare_names:
        exp_tbl = expected_map.get(tbl)
        got_tbl = after.get(tbl)
        if exp_tbl is None or got_tbl is None:
            continue
        if turn.key and all(exp_tbl.column_index(k) is not None for k in turn.key):
            cmp = compare(CompareMode.SET, exp_tbl, got_tbl, key=turn.key, tolerance=tol)
        else:
            cmp = _tables_equal(exp_tbl, got_tbl, tol)
        out.table_comparisons[tbl] = cmp
        if not cmp.correct:
            mismatches.append(f"{tbl}: {cmp.reason}")

    if mismatches:
        out.correct = False
        out.code = "state_mismatch"
        out.reason = "; ".join(mismatches)
        return out

    out.correct = True
    out.code = "match"
    out.reason = f"database post-state matched across {len(out.table_comparisons)} table(s)"
    return out
