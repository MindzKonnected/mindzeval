"""Execution scoring: get the agent's rows, compare them, and replay without the display cap.

Two answers are reported side by side and never merged:

* **as shown**: the rows the user actually received (possibly cut short by a
  display LIMIT). This drives ``correct`` and the verdict.
* **uncapped**: the agent's own SQL re-run without its trailing display LIMIT.
  This answers "was the query logic right?" so a UI row cap isn't mistaken for a
  reasoning error. Skipped when the reference itself has a LIMIT (top-N
  questions), because then the LIMIT is part of the answer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from mindzeval.db import Database, QueryResult
from mindzeval.errors import DatabaseError, SQLGuardError
from mindzeval.schema.case import CompareMode, Tolerance, Turn
from mindzeval.schema.response import AgentResponse
from mindzeval.scoring.compare import Comparison, Table, compare

_DISPLAY_LIMIT = re.compile(r"\s+LIMIT\s+(\d+)(?:\s+OFFSET\s+\d+)?\s*;?\s*$", re.IGNORECASE)
_REFERENCE_LIMIT = re.compile(
    r"\bLIMIT\s+\d+|\bFETCH\s+(?:FIRST|NEXT)\b|\bTOP\s*\(?\s*\d+", re.IGNORECASE
)
REPLAY_MODES = frozenset({CompareMode.SET, CompareMode.ORDERED, CompareMode.TABLE})


@dataclass
class ExecutionScore:
    comparison: Comparison | None = None
    """The rows the user received, compared with the reference."""

    rows_source: str = ""
    """``agent`` (rows returned by the agent) or ``replayed`` (MindzEval ran the agent's SQL)."""

    sql_error: str | None = None
    """The agent's SQL failed or was refused when MindzEval ran it."""

    sql_refused_unsafe: bool = False
    truncated: bool = False
    truncated_subset: bool = False
    """Truncated, and every row shown was correct. Strong evidence, not proof."""

    uncapped: Comparison | None = None
    uncapped_status: str = ""
    """``compared``, ``skipped: <why>`` or ``error: <what>`` (an evaluator-side issue)."""

    replayed_columns: tuple[str, ...] | None = None
    """Columns returned when MindzEval replayed the agent's SQL."""

    replayed_rows: list[dict[str, Any]] | None = None
    """Rows as dicts when MindzEval replayed the agent's SQL."""

    @property
    def scored(self) -> bool:
        return self.comparison is not None

    @property
    def correct(self) -> bool:
        return self.comparison is not None and self.comparison.correct

    @property
    def uncapped_correct(self) -> bool | None:
        return None if self.uncapped is None else self.uncapped.correct


def strip_display_limit(sql: str, *, dialect: str | None = None) -> tuple[str, int | None]:
    """Remove a trailing ``LIMIT``, ``TOP``, or ``FETCH FIRST/NEXT`` from the outer query."""
    try:
        parsed = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        parsed = None

    if isinstance(parsed, exp.Query):
        limit_node = parsed.args.get("limit")
        if limit_node is not None:
            limit_val: int | None = None
            if isinstance(limit_node, exp.Limit) and isinstance(limit_node.expression, exp.Literal):
                try:
                    limit_val = int(limit_node.expression.this)
                except ValueError:
                    limit_val = None
            elif isinstance(limit_node, exp.Fetch):
                cnt = limit_node.args.get("count")
                if isinstance(cnt, exp.Literal):
                    try:
                        limit_val = int(cnt.this)
                    except ValueError:
                        limit_val = None
            if limit_val is not None:
                stripped_tree = parsed.copy()
                stripped_tree.set("limit", None)
                stripped_tree.set("offset", None)
                return stripped_tree.sql(dialect=dialect), limit_val

    match = _DISPLAY_LIMIT.search(sql)
    if not match:
        return sql, None
    return sql[: match.start()].rstrip(), int(match.group(1))


def reference_declares_limit(sql: str | None, *, dialect: str | None = None) -> bool:
    if not sql:
        return False
    try:
        parsed = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        parsed = None
    if isinstance(parsed, exp.Query) and parsed.args.get("limit") is not None:
        return True
    return bool(_REFERENCE_LIMIT.search(sql))


def _score_semantic(turn: Turn, response: AgentResponse) -> Comparison:
    wanted = turn.expect.semantic
    assert wanted is not None
    got = response.semantic_query
    if got is None:
        return Comparison(
            mode=CompareMode.SEMANTIC,
            correct=False,
            code="semantic_mismatch",
            reason="the agent did not return a semantic_query specification",
        )

    def _norm_list(val: Any) -> set[str]:
        if not isinstance(val, (list, tuple, set)):
            return set()
        return {str(x).strip().lower() for x in val if str(x).strip()}

    exp_metrics = _norm_list(wanted.metrics)
    got_metrics = _norm_list(got.get("metrics"))
    if exp_metrics and got_metrics != exp_metrics:
        return Comparison(
            mode=CompareMode.SEMANTIC,
            correct=False,
            code="semantic_mismatch",
            reason=f"expected metrics {sorted(exp_metrics)}, got {sorted(got_metrics)}",
        )
    exp_dims = _norm_list(wanted.dimensions)
    got_dims = _norm_list(got.get("dimensions"))
    if exp_dims and got_dims != exp_dims:
        return Comparison(
            mode=CompareMode.SEMANTIC,
            correct=False,
            code="semantic_mismatch",
            reason=f"expected dimensions {sorted(exp_dims)}, got {sorted(got_dims)}",
        )
    if wanted.filters:
        raw_filters = got.get("filters")
        got_filters = raw_filters if isinstance(raw_filters, dict) else {}
        norm_got = {str(k).strip().lower(): v for k, v in got_filters.items()}
        norm_exp = {str(k).strip().lower(): v for k, v in wanted.filters.items()}
        for k, v in norm_exp.items():
            if k not in norm_got or str(norm_got[k]).strip().lower() != str(v).strip().lower():
                return Comparison(
                    mode=CompareMode.SEMANTIC,
                    correct=False,
                    code="semantic_mismatch",
                    reason=f"semantic filter '{k}' expected {v!r}, got {norm_got.get(k)!r}",
                )
        if wanted.require_exact_filters and set(norm_got) != set(norm_exp):
            return Comparison(
                mode=CompareMode.SEMANTIC,
                correct=False,
                code="semantic_mismatch",
                reason=f"unexpected extra semantic filters: {sorted(set(norm_got) - set(norm_exp))}",
            )
    return Comparison(
        mode=CompareMode.SEMANTIC,
        correct=True,
        code="match",
        reason="semantic metrics, dimensions, and filters matched",
    )


def score_execution(
    turn: Turn,
    response: AgentResponse,
    reference: QueryResult,
    *,
    db: Database | None,
    tolerance: Tolerance,
    uncapped_replay: bool = True,
    hybrid_output_only: bool = False,
) -> ExecutionScore:
    score = ExecutionScore()
    mode = turn.compare
    assert mode is not None and mode is not CompareMode.NONE

    if mode is CompareMode.SEMANTIC:
        sem_cmp = _score_semantic(turn, response)
        if not sem_cmp.correct or (turn.reference_sql is None and not turn.has_static_expected):
            score.comparison = sem_cmp
            return score
        mode = CompareMode.SET if turn.key else CompareMode.TABLE

    effective_output_only = mode is CompareMode.OUTPUT or hybrid_output_only
    agent_table: Table | None = None
    if response.rows is not None:
        agent_table = Table.from_dicts(response.rows, response.columns)
        score.rows_source = "agent"
    elif effective_output_only:
        # For SQL+Python hybrids, do not replay broad intermediate SQL against reference rows;
        # if reference is a single value and agent returned an answer string, compare scalar output.
        if response.answer and len(reference.rows) == 1 and len(reference.columns) == 1:
            from mindzeval.scoring.values import as_number

            ref_val = reference.rows[0][0]
            ref_num = as_number(ref_val)
            if ref_num is not None:
                ans_num = as_number(response.answer)
                if ans_num is not None:
                    agent_table = Table((reference.columns[0],), [(ans_num,)])
                    score.rows_source = "agent"
                else:
                    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", response.answer)
                    if len(nums) == 1:
                        agent_table = Table((reference.columns[0],), [(as_number(nums[0]),)])
                        score.rows_source = "agent"
            else:
                agent_table = Table((reference.columns[0],), [(response.answer.strip(),)])
                score.rows_source = "agent"
    elif response.sql and db is not None:
        try:
            replay = db.fetch(response.sql, _params(response.params))
        except SQLGuardError as exc:
            score.sql_error = f"refused: {exc}"
            score.sql_refused_unsafe = exc.unsafe
        except DatabaseError as exc:
            score.sql_error = str(exc)
        else:
            agent_table = Table(replay.columns, replay.rows)
            score.rows_source = "replayed"
            score.replayed_columns = replay.columns
            score.replayed_rows = replay.as_dicts()
            if replay.truncated:
                score.truncated = True
    if agent_table is None:
        return score

    compare_mode = (
        (
            CompareMode.SCALAR
            if len(reference.rows) == 1 and len(reference.columns) == 1
            else (CompareMode.SET if turn.key else CompareMode.TABLE)
        )
        if mode is CompareMode.OUTPUT
        else mode
    )

    is_static_count = (
        turn.reference_sql is None
        and isinstance(turn.expected_rows, int)
        and compare_mode is not CompareMode.SCALAR
        and not reference.rows
    )

    if is_static_count:
        assert isinstance(turn.expected_rows, int)
        score.comparison = _compare_static_row_count(
            compare_mode, turn.expected_rows, agent_table, turn.key
        )
    else:
        ref_table = Table(reference.columns, reference.rows)
        score.comparison = compare(
            compare_mode, ref_table, agent_table, key=turn.key, tolerance=tolerance
        )

    if effective_output_only:
        score.uncapped_status = "skipped: output-only comparison mode"
        return score

    dialect = db.dialect if db is not None else None
    stripped, limit = (
        strip_display_limit(response.sql, dialect=dialect) if response.sql else (None, None)
    )
    score.truncated = bool(response.truncated) or (
        limit is not None
        and len(agent_table.rows) >= limit
        and not reference_declares_limit(turn.reference_sql, dialect=dialect)
    )
    c = score.comparison
    score.truncated_subset = (
        score.truncated and not c.correct and c.spurious_n == 0 and c.agent_n > 0
    )

    if not uncapped_replay:
        score.uncapped_status = "skipped: disabled in config"
    elif compare_mode not in REPLAY_MODES:
        score.uncapped_status = f"skipped: not needed for {compare_mode} cases"
    elif not response.sql:
        score.uncapped_status = "skipped: the agent returned no SQL"
    elif reference_declares_limit(turn.reference_sql, dialect=dialect):
        score.uncapped_status = (
            "skipped: the reference has its own LIMIT, so the agent's is part of the answer"
        )
    elif limit is None:
        score.uncapped_status = "skipped: the agent's SQL has no trailing LIMIT"
    elif db is None:
        score.uncapped_status = "skipped: no database configured"
    else:
        try:
            full = db.fetch(stripped or "", _params(response.params))
        except (SQLGuardError, DatabaseError) as exc:
            score.uncapped_status = f"error: {exc}"
        else:
            if full.truncated:
                score.uncapped_status = "skipped: result too large to compare"
            elif is_static_count:
                assert isinstance(turn.expected_rows, int)
                score.uncapped = _compare_static_row_count(
                    compare_mode, turn.expected_rows, Table(full.columns, full.rows), turn.key
                )
                score.uncapped_status = "compared"
            else:
                score.uncapped = compare(
                    compare_mode,
                    ref_table,
                    Table(full.columns, full.rows),
                    key=turn.key,
                    tolerance=tolerance,
                )
                score.uncapped_status = "compared"
    return score


def _compare_static_row_count(
    mode: CompareMode,
    expected_n: int,
    agent_table: Table,
    key: list[str] | None,
) -> Comparison:
    agent_n = len(agent_table.rows)
    missing_keys = [k for k in (key or []) if agent_table.column_index(k) is None]
    if missing_keys:
        return Comparison(
            mode=mode,
            correct=False,
            code="missing_columns",
            reason=f"agent output is missing key column(s): {', '.join(missing_keys)}",
            reference_n=expected_n,
            agent_n=agent_n,
            precision=0.0,
            recall=0.0,
            f1=0.0,
            set_match=False,
            ordered_match=False,
        )
    if agent_n == expected_n:
        return Comparison(
            mode=mode,
            correct=True,
            code="match",
            reason=f"matched {expected_n} expected rows",
            reference_n=expected_n,
            agent_n=agent_n,
            precision=1.0,
            recall=1.0,
            f1=1.0,
            set_match=True,
            ordered_match=True,
        )
    if agent_n < expected_n:
        rec = round(agent_n / expected_n, 4) if expected_n else 0.0
        f1_val = round(2 * rec / (1.0 + rec), 4) if rec else 0.0
        return Comparison(
            mode=mode,
            correct=False,
            code="missing_rows",
            reason=f"expected {expected_n} rows, got {agent_n} (missing {expected_n - agent_n})",
            reference_n=expected_n,
            agent_n=agent_n,
            precision=1.0,
            recall=rec,
            f1=f1_val,
            set_match=False,
            ordered_match=False,
            missing_n=expected_n - agent_n,
        )
    prec = round(expected_n / agent_n, 4) if agent_n else 0.0
    f1_val = round(2 * prec / (1.0 + prec), 4) if prec else 0.0
    return Comparison(
        mode=mode,
        correct=False,
        code="extra_rows",
        reason=f"expected {expected_n} rows, got {agent_n} (extra {agent_n - expected_n})",
        reference_n=expected_n,
        agent_n=agent_n,
        precision=prec,
        recall=1.0,
        f1=f1_val,
        set_match=False,
        ordered_match=False,
        spurious_n=agent_n - expected_n,
    )


def _params(params: dict[str, Any] | list[Any] | None) -> Any:
    return params or None
