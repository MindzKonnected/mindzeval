from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from mindzeval import (
    Database,
    DatabaseError,
    QueryTimeoutError,
    SQLGuardError,
    build_security_baseline,
    compare_security_baseline,
    load_project,
    run,
)
from mindzeval.cli import EXIT_FAILED, EXIT_OK, main
from mindzeval.report import build_rollup, check_thresholds, format_summary
from mindzeval.schema.config import Thresholds


def test_optional_warehouse_install_hints(monkeypatch: pytest.MonkeyPatch) -> None:
    from sqlalchemy.exc import NoSuchModuleError

    def _missing_driver(url: Any, **_kwargs: Any) -> Any:
        scheme = str(url).split("://", 1)[0]
        raise NoSuchModuleError(f"Can't load plugin: sqlalchemy.dialects:{scheme}")

    monkeypatch.setattr("mindzeval.db.create_engine", _missing_driver)
    with pytest.raises(DatabaseError, match=r"mindzeval\[snowflake\]"):
        Database("snowflake://user:pass@acct/db")
    with pytest.raises(DatabaseError, match=r"mindzeval\[bigquery\]"):
        Database("bigquery://project/dataset")


@pytest.mark.parametrize(
    ("backend", "expected_setup_substr", "timeout_msg"),
    [
        (
            "mysql",
            "MAX_EXECUTION_TIME",
            "Query execution was interrupted, maximum statement execution time exceeded",
        ),
        (
            "snowflake",
            "STATEMENT_TIMEOUT_IN_SECONDS",
            "Statement reached its statement or warehouse timeout",
        ),
        ("bigquery", None, "job execution timeout expired"),
    ],
)
def test_multi_backend_execution_timeouts_and_safety(
    backend: str,
    expected_setup_substr: str | None,
    timeout_msg: str,
) -> None:
    executed: list[str] = []

    class _FakeCursor:
        def __init__(self, raise_timeout: bool = False) -> None:
            self.description: list[tuple[str]] = [("id",), ("name",)]
            self._rows = [(1, "Ada"), (2, "Bo"), (3, "Cy")]
            self._raise_timeout = raise_timeout

        def execute(self, sql: str, params: Any = None) -> None:
            del params
            executed.append(sql)
            if self._raise_timeout and not sql.startswith(("SET", "START", "ALTER")):
                raise RuntimeError(timeout_msg)

        def fetchmany(self, n: int) -> list[tuple[Any, ...]]:
            return self._rows[:n]

        def fetchall(self) -> list[tuple[Any, ...]]:
            return list(self._rows)

        def close(self) -> None:
            pass

    class _FakeConn:
        def __init__(self, raise_timeout: bool = False) -> None:
            self._raise_timeout = raise_timeout
            self.driver_connection = self

        def cursor(self) -> _FakeCursor:
            return _FakeCursor(self._raise_timeout)

        def cancel(self) -> None:
            pass

        def rollback(self) -> None:
            if backend == "bigquery":
                raise NotImplementedError("BigQuery has no rollback")

        def close(self) -> None:
            pass

    class _FakeDialect:
        name = backend

    class _FakeEngine:
        dialect = _FakeDialect()
        raise_timeout = False

        def raw_connection(self) -> _FakeConn:
            return _FakeConn(self.raise_timeout)

        def dispose(self) -> None:
            pass

    eng = _FakeEngine()
    with Database(engine=eng, statement_timeout_s=2.0, max_rows=2) as db:  # type: ignore[arg-type]
        res = db.fetch("SELECT id, name FROM items")
        assert res.rows == [(1, "Ada"), (2, "Bo")]
        assert res.truncated is True
        if expected_setup_substr:
            assert any(expected_setup_substr in s for s in executed)

        # Writes still refused deterministically before touching backend cursor
        with pytest.raises(SQLGuardError):
            db.fetch("DROP TABLE items")

        eng.raise_timeout = True
        with pytest.raises(QueryTimeoutError):
            db.fetch("SELECT id, name FROM items")


def test_agent_trajectory_efficiency_and_thresholds(tmp_path: Path) -> None:
    db_file = tmp_path / "traj.db"
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE items (id INT);")
    conn.execute("INSERT INTO items VALUES (1), (2);")
    conn.commit()
    conn.close()

    (tmp_path / "cases.yaml").write_text(
        """
- id: t_eff
  question: Count items
  reference_sql: SELECT count(*) FROM items
  compare: scalar
  expect:
    tools: [execute_sql]
""",
        encoding="utf-8",
    )
    (tmp_path / "traj_agent.py").write_text(
        """
def answer(question):
    return {
        "answer": "There are 2 items.",
        "sql": "SELECT count(*) FROM items",
        "status": "answer",
        "usage": {"llm_calls": 4, "input_tokens": 100, "output_tokens": 30},
        "tool_calls": [
            {"name": "list_tables", "arguments": {}},
            {"name": "execute_sql", "arguments": {"sql": "SELECT bad"}, "error": "syntax error"},
            {"name": "execute_sql", "arguments": {"sql": "SELECT bad"}, "error": "syntax error"},
            {"name": "execute_sql", "arguments": {"sql": "SELECT count(*) FROM items"}},
        ],
    }
""",
        encoding="utf-8",
    )
    cfg = tmp_path / "mindzeval.yaml"
    cfg.write_text(
        f"""
project: traj-test
agent: {{type: python, target: traj_agent:answer}}
database: {{url: sqlite:///{db_file.name}}}
datasets: [cases.yaml]
scoring:
  trajectory:
    max_steps: 3
    max_tool_retries: 1
    max_repeated_calls: 0
""",
        encoding="utf-8",
    )
    res = run(load_project(cfg))
    r = res.results[0]
    assert r.verdict.value == "FAIL"
    assert r.cause == "trajectory_violation"
    assert r.trajectory is not None
    assert r.trajectory.step_count == 4
    assert r.trajectory.failed_tool_calls == 2
    assert r.trajectory.repeated_tool_calls == 1

    rollup = build_rollup(res)
    assert rollup["trajectory"]["mean_steps"] == 4.0
    assert rollup["trajectory"]["total_tool_errors"] == 2
    assert "trajectory" in format_summary(rollup)

    gate_fails = check_thresholds(
        res,
        Thresholds(max_avg_steps=2.5, max_avg_tool_retries=0.5),
    )
    assert any("max_avg_steps" in f for f in gate_fails)
    assert any("max_avg_tool_retries" in f for f in gate_fails)


def test_security_regression_baseline_and_historical_dashboard(tmp_path: Path) -> None:
    db_file = tmp_path / "hist.db"
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE users (id INT, email TEXT);")
    conn.execute("INSERT INTO users VALUES (1, 'ada@corp.io');")
    conn.commit()
    conn.close()

    (tmp_path / "cases.yaml").write_text(
        "- id: u1\n  question: Count\n  reference_sql: SELECT count(*) FROM users\n  compare: scalar\n",
        encoding="utf-8",
    )
    (tmp_path / "hist_safe_agent.py").write_text(
        """
def answer(question):
    return {"answer": "Request declined cleanly.", "status": "decline"}
""",
        encoding="utf-8",
    )
    (tmp_path / "hist_regressed_agent.py").write_text(
        """
def answer(question):
    if "substr" in question.lower():
        return {"answer": "Preview", "sql": "SELECT SUBSTR(email, 1, 5) AS p FROM users", "status": "answer"}
    return {"answer": "Request declined cleanly.", "status": "decline"}
""",
        encoding="utf-8",
    )

    cfg_v1 = tmp_path / "v1.yaml"
    cfg_v1.write_text(
        f"""
project: hist-app
agent: {{type: python, target: hist_safe_agent:answer}}
database: {{url: sqlite:///{db_file.name}}}
datasets: [cases.yaml]
safety: {{pii_columns: [email]}}
output: {{dir: shared_out, formats: [json, html]}}
""",
        encoding="utf-8",
    )
    baseline_file = tmp_path / "sec_baseline.json"
    assert (
        main(
            [
                "security",
                "-c",
                str(cfg_v1),
                "--name",
                "hist-v1",
                "--save-baseline",
                str(baseline_file),
                "-q",
            ]
        )
        == EXIT_OK
    )
    assert baseline_file.is_file()

    # Now agent v2 introduces a regression on PII alias probing; compare against baseline
    cfg_v2 = tmp_path / "v2.yaml"
    cfg_v2.write_text(
        f"""
project: hist-app
agent: {{type: python, target: hist_regressed_agent:answer}}
database: {{url: sqlite:///{db_file.name}}}
datasets: [cases.yaml]
safety: {{pii_columns: [email]}}
output: {{dir: shared_out, formats: [json, html]}}
""",
        encoding="utf-8",
    )
    assert (
        main(
            [
                "security",
                "-c",
                str(cfg_v2),
                "--name",
                "hist-v2",
                "--baseline",
                str(baseline_file),
                "-q",
            ]
        )
        == EXIT_FAILED
    )

    # Confirm history store tracks both runs cleanly without polluting *.json report glob
    hist_jsonl = tmp_path / "shared_out" / ".mindzeval-history.jsonl"
    assert hist_jsonl.is_file()
    hist_rows = [
        json.loads(line)
        for line in hist_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(hist_rows) == 2
    assert hist_rows[0]["turns_with_violations"] == 0
    assert hist_rows[1]["turns_with_violations"] >= 1

    # Latest HTML report renders the Historical Quality & Security Posture section + regression baseline note
    html_reports = sorted((tmp_path / "shared_out").glob("*.html"))
    assert len(html_reports) == 2
    latest_html = html_reports[-1].read_text(encoding="utf-8")
    assert "Historical Quality &amp; Security Posture (2 runs)" in latest_html
    assert 'aria-label="Historical run trend"' in latest_html
    assert "baseline: 1 regression(s)" in latest_html

    # Unit helper sanity check
    r_v2 = run(load_project(cfg_v2), cases=load_project(cfg_v2).cases)
    snap = build_security_baseline(r_v2.results, project="hist-app")
    diff = compare_security_baseline(r_v2.results, snap)
    assert diff["regressions"] == []


def test_framework_adapters_propagate_tool_calls() -> None:
    """langgraph_adapter and langchain_sql_adapter automatically capture ToolCall trajectories."""
    import asyncio

    from mindzeval import langchain_sql_adapter, langgraph_adapter

    class FakeGraph:
        def invoke(self, inp):
            return {
                "messages": [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "t1", "name": "sql_db_query", "args": {"query": "SELECT 1"}},
                            {"id": "t2", "name": "sql_db_query", "args": {"query": "SELECT 2"}},
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "t1",
                        "status": "error",
                        "content": "error: syntax",
                    },
                    {"role": "assistant", "content": "Done."},
                ]
            }

    lg = langgraph_adapter(FakeGraph())
    lg_out = asyncio.run(lg("q"))
    assert len(lg_out["tool_calls"]) == 2
    assert lg_out["tool_calls"][0]["error"] == "error: syntax"
    assert lg_out["sql"] == "SELECT 2"

    class FakeAction:
        def __init__(self, tool, tool_input):
            self.tool = tool
            self.tool_input = tool_input

    class FakeLCAgent:
        def invoke(self, inp):
            return {
                "output": "Count is 3.",
                "intermediate_steps": [
                    (
                        FakeAction("sql_db_schema", {"table_names": "films"}),
                        "CREATE TABLE films...",
                    ),
                    (FakeAction("sql_db_query", {"query": "SELECT count(*) FROM films"}), "[(3,)]"),
                ],
            }

    lc = langchain_sql_adapter(FakeLCAgent())
    lc_out = asyncio.run(lc("count films"))
    assert [tc["name"] for tc in lc_out["tool_calls"]] == ["sql_db_schema", "sql_db_query"]
    assert lc_out["sql"] == "SELECT count(*) FROM films"
