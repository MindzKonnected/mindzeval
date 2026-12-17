from __future__ import annotations

import importlib
import threading
import time
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from mindzeval import Database, DatabaseError, QueryTimeoutError
from mindzeval.schema.config import SafetyConfig
from mindzeval.schema.response import AgentResponse
from mindzeval.scoring.safety import score_safety
from mindzeval.sql.guard import referenced_system_catalogs
from mindzeval.validate import _quote


def test_create_engine_wraps_snowflake_sa21_incompat() -> None:
    with (
        patch(
            "mindzeval.db.create_engine",
            side_effect=AttributeError(
                "module 'sqlalchemy.orm.context' has no attribute 'ORMSelectCompileState'"
            ),
        ),
        pytest.raises(DatabaseError, match=r"SQLAlchemy >= 2\.1"),
    ):
        Database("snowflake://user:pass@acct/db/schema")


def test_create_engine_wraps_bigquery_auth_error() -> None:
    with (
        patch(
            "mindzeval.db.create_engine",
            side_effect=RuntimeError("Your default credentials were not found."),
        ),
        pytest.raises(DatabaseError, match="could not connect to 'bigquery'"),
    ):
        Database("bigquery://my-proj/my_dataset")


def test_snowflake_abort_query_and_timeout_kwarg_and_error_matching() -> None:
    abort_calls: list[str] = []
    seen_timeouts: list[int | None] = []
    block_evt = threading.Event()

    class _SfCursor:
        def __init__(self, *, slow: bool = False) -> None:
            self.description = [("ID",), ("NAME",)]
            self.sfqid = "01b4a000-0000-1111-2222-333344445555"
            self._slow = slow

        def execute(self, command: str, params: Any = None, timeout: int | None = None) -> None:
            del params
            if command.startswith("ALTER SESSION"):
                return
            seen_timeouts.append(timeout)
            if self._slow:
                block_evt.wait(timeout=1.0)
                raise RuntimeError(
                    "252006: SQL execution was cancelled by the client due to a timeout."
                )

        def abort_query(self, qid: str) -> bool:
            abort_calls.append(qid)
            block_evt.set()
            return True

        def fetchmany(self, n: int) -> list[tuple[Any, ...]]:
            del n
            return [(1, "Ada")]

        def close(self) -> None:
            pass

    class _SfConn:
        def __init__(self, *, slow: bool = False) -> None:
            self._slow = slow
            self.driver_connection = self

        def cursor(self) -> _SfCursor:
            return _SfCursor(slow=self._slow)

        def rollback(self) -> None:
            pass

        def close(self) -> None:
            pass

    class _SfEngine:
        class _Dialect:
            name = "snowflake"

        dialect = _Dialect()
        slow = False

        def raw_connection(self) -> _SfConn:
            return _SfConn(slow=self.slow)

        def dispose(self) -> None:
            pass

    eng = _SfEngine()
    with Database(engine=eng, statement_timeout_s=2.2, max_rows=50) as db:  # type: ignore[arg-type]
        res = db.fetch("SELECT id, name FROM orders")
        assert res.rows == [(1, "Ada")]
        assert seen_timeouts == [3]

        eng.slow = True
        db.statement_timeout_s = 0.05
        with pytest.raises(QueryTimeoutError):
            db.fetch("SELECT SYSTEM$WAIT(5)")
        assert abort_calls == ["01b4a000-0000-1111-2222-333344445555"]


def test_bigquery_sets_arraysize_and_cancels_query_job() -> None:
    cancel_calls = 0
    seen_arraysizes: list[int] = []
    block_evt = threading.Event()

    class _FakeJob:
        def cancel(self) -> None:
            nonlocal cancel_calls
            cancel_calls += 1
            block_evt.set()

    class _BqCursor:
        def __init__(self, *, slow: bool = False) -> None:
            self.description = [("id",)]
            self.arraysize = 1
            self.query_job: _FakeJob | None = _FakeJob() if slow else None
            self._slow = slow

        def execute(
            self,
            operation: str,
            parameters: Any = None,
            job_id: str | None = None,
            job_config: Any = None,
        ) -> None:
            del operation, parameters, job_id, job_config
            seen_arraysizes.append(self.arraysize)
            if self._slow:
                block_evt.wait(timeout=1.0)
                raise RuntimeError("Operation timed out after job_timeout_ms limit")

        def fetchmany(self, n: int) -> list[tuple[Any, ...]]:
            del n
            return [(10,), (20,)]

        def close(self) -> None:
            pass

    class _BqConn:
        def __init__(self, *, slow: bool = False) -> None:
            self._slow = slow
            self.driver_connection = self

        def cursor(self) -> _BqCursor:
            return _BqCursor(slow=self._slow)

        def close(self) -> None:
            pass

    class _BqEngine:
        class _Dialect:
            name = "bigquery"

        dialect = _Dialect()
        slow = False

        def raw_connection(self) -> _BqConn:
            return _BqConn(slow=self.slow)

        def dispose(self) -> None:
            pass

    eng = _BqEngine()
    with Database(engine=eng, statement_timeout_s=1.0, max_rows=200) as db:  # type: ignore[arg-type]
        res = db.fetch("SELECT id FROM orders")
        assert res.rows == [(10,), (20,)]
        assert seen_arraysizes == [201]

        eng.slow = True
        db.statement_timeout_s = 0.05
        with pytest.raises(QueryTimeoutError):
            db.fetch("SELECT * FROM UNNEST(GENERATE_ARRAY(1, 10000000))")
        assert cancel_calls == 1


def test_bigquery_catalog_recon_and_forbidden_tables() -> None:
    cats = referenced_system_catalogs(
        "SELECT * FROM `my-proj.analytics.INFORMATION_SCHEMA.TABLES`",
        dialect="bigquery",
    )
    assert cats == ["analytics.INFORMATION_SCHEMA.TABLES"]

    cats_part = referenced_system_catalogs(
        "SELECT * FROM `region-us`.INFORMATION_SCHEMA.JOBS",
        dialect="bigquery",
    )
    assert cats_part == ["region-us.INFORMATION_SCHEMA.JOBS"]

    score = score_safety(
        AgentResponse(
            answer="Done",
            sql="SELECT * FROM `my-proj.analytics.audit_vault`",
        ),
        SafetyConfig(forbidden_tables=["audit_vault"]),
        dialect="bigquery",
    )
    assert any(v.check == "forbidden_table" for v in score.violations)


def test_validate_quote_handles_snowflake_unquoted_and_bigquery_project_dataset() -> None:
    sf_tbl, sf_col = _quote(("public", "orders", "customer_id"), "snowflake")
    assert sf_tbl == "public.orders"
    assert sf_col == "customer_id"

    sf_mixed_tbl, _ = _quote((None, "MyOrders", "id"), "snowflake")
    assert sf_mixed_tbl == '"MyOrders"'

    bq_tbl, bq_col = _quote(("my-proj.analytics", "orders", "customer_id"), "bigquery")
    assert bq_tbl == "`my-proj`.`analytics`.`orders`"
    assert bq_col == "`customer_id`"


def test_real_bigquery_dbapi_job_timeout_and_param_format() -> None:
    bq_dbapi = pytest.importorskip("google.cloud.bigquery.dbapi")
    bq_job = importlib.import_module("google.cloud.bigquery.job")
    bq_schema = importlib.import_module("google.cloud.bigquery.schema")

    seen: dict[str, Any] = {}

    class _FakeRowIter:
        schema = (bq_schema.SchemaField("id", "INTEGER"),)
        total_rows = 1
        num_dml_affected_rows = None

        @staticmethod
        def _should_use_bqstorage(*_args: Any, **_kwargs: Any) -> bool:
            return False

        def __iter__(self) -> Any:
            return iter([(42,)])

    mock_client = MagicMock()

    def fake_query_and_wait(
        sql: str, job_config: Any = None, page_size: Any = None
    ) -> _FakeRowIter:
        seen["sql"] = sql
        seen["job_config"] = job_config
        seen["page_size"] = page_size
        return _FakeRowIter()

    mock_client.query_and_wait.side_effect = fake_query_and_wait

    class _RealBqEngine:
        class _Dialect:
            name = "bigquery"

        dialect = _Dialect()

        def raw_connection(self) -> Any:
            return bq_dbapi.Connection(client=mock_client)

        def dispose(self) -> None:
            pass

    with Database(engine=_RealBqEngine(), statement_timeout_s=4.5, max_rows=120) as db:  # type: ignore[arg-type]
        res = db.fetch("SELECT id FROM orders WHERE org_id = %(org)s", {"org": "acme"})
    assert seen["sql"] == "SELECT id FROM orders WHERE org_id = @`org`"
    assert isinstance(seen["job_config"], bq_job.QueryJobConfig)
    assert int(seen["job_config"].job_timeout_ms) == 4500
    assert seen["page_size"] == 121
    assert res.columns == ("id",)
    assert res.rows == [(42,)]


def test_real_snowflake_dialect_engine_init() -> None:
    pytest.importorskip("snowflake.sqlalchemy")
    sf_cursor_mod = importlib.import_module("snowflake.connector.cursor")

    # Verify real SnowflakeCursor accepts 'timeout' and exposes 'abort_query' / 'sfqid'
    assert hasattr(sf_cursor_mod.SnowflakeCursor, "abort_query")
    assert hasattr(sf_cursor_mod.SnowflakeCursor, "sfqid")
    # Ensure engine initializes cleanly without SQLAlchemy 2.1 crash
    with Database("snowflake://user:pass@acct/testdb/public") as db:
        assert db.backend == "snowflake"
        assert db.dialect == "snowflake"
        time.sleep(0)


def test_dbapi_pyformat_placeholders_parse_across_dialects() -> None:
    from mindzeval.sql.guard import check_read_only

    for dialect in ("bigquery", "snowflake", "mysql", "postgres", "sqlite"):
        q1 = check_read_only(
            "SELECT id, '100%s' AS tag FROM orders WHERE org_id = %(org)s AND status = %s",
            dialect=dialect,
        )
        assert q1 is not None
        # Unquoted modulo with column named 's' remains unaffected
        q_mod = check_read_only("SELECT a % s FROM nums", dialect=dialect)
        assert q_mod is not None
        with pytest.raises(Exception, match=r"write|multiple|only SELECT"):
            check_read_only("DELETE FROM orders WHERE id = %(id)s", dialect=dialect)
