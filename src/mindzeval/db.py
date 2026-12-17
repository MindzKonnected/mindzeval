"""Read-only query execution for reference SQL, replays and validator probes.

Three layers keep execution safe:

1. :func:`~mindzeval.sql.check_read_only` refuses anything but one read query.
2. Each query runs in a read-only transaction (Postgres) or a read-only
   connection (SQLite), with a statement timeout, and is always rolled back.
3. The connection should use a login that only has read access.

Queries run through the driver's own cursor, so the agent's SQL is executed with
its own bind-parameter style (``%(name)s`` for psycopg2, ``?`` / ``:name`` for
SQLite) exactly as the agent ran it.
"""

from __future__ import annotations

import contextlib
import importlib
import inspect
import math
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any

import sqlglot
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.exc import ArgumentError, NoSuchModuleError
from sqlalchemy.pool import NullPool

from mindzeval.errors import DatabaseError, QueryTimeoutError, SQLGuardError
from mindzeval.sql.guard import check_read_only, dialect_from_url

SUPPORTED_BACKENDS = (
    "postgresql",
    "sqlite",
    "mysql",
    "mariadb",
    "snowflake",
    "bigquery",
    "duckdb",
    "mssql",
    "oracle",
    "clickhouse",
    "trino",
    "databricks",
    "redshift",
)
_PG_QUERY_CANCELED = "57014"
_INSTALL_HINTS: dict[str, str] = {
    "postgresql": "mindzeval[postgres]",
    "mysql": "mindzeval[mysql]",
    "mariadb": "mindzeval[mysql]",
    "snowflake": "mindzeval[snowflake]",
    "bigquery": "mindzeval[bigquery]",
    "duckdb": "mindzeval[duckdb]",
    "mssql": "mindzeval[mssql]",
    "oracle": "mindzeval[oracle]",
    "clickhouse": "mindzeval[clickhouse]",
    "trino": "mindzeval[trino]",
    "databricks": "mindzeval[databricks]",
    "redshift": "mindzeval[redshift]",
}


@dataclass(frozen=True)
class QueryResult:
    """Rows returned by one query, with column names in order."""

    columns: tuple[str, ...]
    rows: list[tuple[Any, ...]]
    elapsed_ms: float = 0.0
    sql: str = field(default="", repr=False)
    _row_count: int | None = field(default=None, repr=False)
    truncated: bool = False

    @property
    def row_count(self) -> int:
        return self._row_count if self._row_count is not None else len(self.rows)

    def as_dicts(self) -> list[dict[str, Any]]:
        """Rows as dicts. Repeated column names get a ``_2``, ``_3`` suffix."""
        names = _unique_names(self.columns)
        return [dict(zip(names, row, strict=True)) for row in self.rows]


def resolve_sqlite_url(url: str, base_dir: str | Path) -> str:
    """Make a relative SQLite file path absolute against ``base_dir``. Other URLs pass through."""
    prefix = "sqlite:///"
    if not url.startswith(prefix):
        return url
    path = url[len(prefix) :]
    if not path or path.startswith(":memory:") or path.startswith("/") or Path(path).is_absolute():
        return url
    return prefix + (Path(base_dir) / path).resolve().as_posix()


class Database:
    """A read-only connection to the customer's database.

    ``url`` is a SQLAlchemy URL. Pass ``engine`` instead to reuse an existing
    SQLAlchemy engine (useful in tests); read-only protection still applies per query.
    """

    def __init__(
        self,
        url: str | None = None,
        *,
        engine: Engine | None = None,
        statement_timeout_s: float = 30.0,
        dialect: str | None = None,
        forbidden_functions: Iterable[str] = (),
        max_rows: int | None = 25_000,
        allow_temp_pipelines: bool = False,
        read_only: bool = True,
    ) -> None:
        if (url is None) == (engine is None):
            raise ValueError("pass exactly one of 'url' or 'engine'")
        self.statement_timeout_s = statement_timeout_s
        self.max_rows = max_rows
        self._url = str(url) if url is not None else ""
        self._allow_temp_pipelines = allow_temp_pipelines
        self._read_only = read_only
        self._forbidden = tuple(forbidden_functions)
        self._engine = (
            engine if engine is not None else _create_engine(str(url), read_only=read_only)
        )
        backend = self._engine.dialect.name
        if backend not in SUPPORTED_BACKENDS:
            self._engine.dispose()
            raise DatabaseError(
                f"the '{backend}' database is not supported yet "
                f"(supported: {', '.join(SUPPORTED_BACKENDS)})"
            )
        self.backend = backend
        self.dialect = dialect or dialect_from_url(backend) or backend

    @property
    def engine(self) -> Engine:
        return self._engine

    def _postgres_exec(
        self,
        raw: Any,
        sql: str,
        params: Sequence[Any] | dict[str, Any] | None,
        timeout: float,
        limit: int | None,
    ) -> tuple[list[tuple[Any, ...]], tuple[str, ...], bool]:
        driver_conn = getattr(raw, "driver_connection", raw)
        autocommit_mode = bool(getattr(driver_conn, "autocommit", False))
        # Ensure we are inside a transaction block so SET TRANSACTION / SET LOCAL stick.
        if autocommit_mode:
            setup_cur = raw.cursor()
            try:
                setup_cur.execute("BEGIN")
            finally:
                setup_cur.close()

        timeout_ms = max(1, int(timeout * 1000))
        lock_ms = max(1, min(timeout_ms, 2_000))
        setup_cur = raw.cursor()
        try:
            setup_cur.execute("SET TRANSACTION READ ONLY")
            setup_cur.execute(f"SET LOCAL statement_timeout = {timeout_ms}")
            setup_cur.execute(f"SET LOCAL lock_timeout = {lock_ms}")
            setup_cur.execute(
                f"SET LOCAL idle_in_transaction_session_timeout = {max(timeout_ms, 1000)}"
            )
        finally:
            setup_cur.close()

        timed_out_by_watchdog = False

        def _cancel_pg() -> None:
            nonlocal timed_out_by_watchdog
            timed_out_by_watchdog = True
            cancel_fn = getattr(driver_conn, "cancel", None)
            if callable(cancel_fn):
                with contextlib.suppress(Exception):
                    cancel_fn()

        watchdog = threading.Timer(timeout + 0.25, _cancel_pg)
        watchdog.daemon = True
        watchdog.start()
        clean_sql = sql.rstrip().rstrip(";").rstrip()
        try:
            # Use a server-side named cursor when row-capped so Postgres stops at limit + 1 tuples.
            # psycopg2 rejects cursor(name=...) when driver autocommit=True even after SQL BEGIN.
            if (
                limit is not None
                and limit > 0
                and not autocommit_mode
                and hasattr(driver_conn, "cursor")
            ):
                cur_name = f"mz_ro_{uuid.uuid4().hex[:10]}"
                try:
                    cursor = driver_conn.cursor(name=cur_name)
                except TypeError:
                    cursor = raw.cursor()
                    return self._exec_with_cleanup(cursor, sql, params, limit)
                try:
                    if hasattr(cursor, "itersize"):
                        cursor.itersize = min(limit + 1, 2_000)
                    if params:
                        cursor.execute(clean_sql, params)
                    else:
                        cursor.execute(clean_sql)
                    batch = cursor.fetchmany(limit + 1)
                    description = cursor.description or ()
                    columns = tuple(str(d[0]) for d in description)
                    truncated = len(batch) > limit
                    rows = [tuple(r) for r in (batch[:limit] if truncated else batch)]
                    return rows, columns, truncated
                finally:
                    cursor.close()
            cursor = raw.cursor()
            return self._exec_with_cleanup(cursor, sql, params, limit)
        except Exception as exc:
            if timed_out_by_watchdog:
                raise QueryTimeoutError(f"the query ran longer than {timeout:g}s") from exc
            raise
        finally:
            watchdog.cancel()
            if autocommit_mode:
                with contextlib.suppress(Exception):
                    rb_cur = raw.cursor()
                    try:
                        rb_cur.execute("ROLLBACK")
                    finally:
                        rb_cur.close()

    @staticmethod
    def _exec_with_cleanup(
        cursor: Any,
        sql: str,
        params: Sequence[Any] | dict[str, Any] | None,
        limit: int | None,
    ) -> tuple[list[tuple[Any, ...]], tuple[str, ...], bool]:
        try:
            return _run(cursor, sql, params, max_rows=limit)
        finally:
            cursor.close()

    @staticmethod
    def _exec_with_watchdog(
        driver_conn: Any,
        cursor: Any,
        sql: str,
        params: Sequence[Any] | dict[str, Any] | None,
        timeout: float,
        limit: int | None,
        *,
        execute_kwargs: dict[str, Any] | None = None,
    ) -> tuple[list[tuple[Any, ...]], tuple[str, ...], bool]:
        timed_out_by_watchdog = False

        def _cancel() -> None:
            nonlocal timed_out_by_watchdog
            timed_out_by_watchdog = True
            _cancel_active_query(cursor, driver_conn)

        watchdog = threading.Timer(timeout + 0.25, _cancel)
        watchdog.daemon = True
        watchdog.start()
        try:
            return _run(cursor, sql, params, max_rows=limit, execute_kwargs=execute_kwargs)
        except Exception as exc:
            if timed_out_by_watchdog or _is_timeout_exception(exc):
                raise QueryTimeoutError(f"the query ran longer than {timeout:g}s") from exc
            raise
        finally:
            watchdog.cancel()
            with contextlib.suppress(Exception):
                cursor.close()

    def _mysql_exec(
        self,
        raw: Any,
        sql: str,
        params: Sequence[Any] | dict[str, Any] | None,
        timeout: float,
        limit: int | None,
    ) -> tuple[list[tuple[Any, ...]], tuple[str, ...], bool]:
        driver_conn = getattr(raw, "driver_connection", raw)
        timeout_ms = max(1, int(timeout * 1000))
        setup_cur = raw.cursor()
        try:
            with contextlib.suppress(Exception):
                setup_cur.execute("SET TRANSACTION READ ONLY")
            with contextlib.suppress(Exception):
                setup_cur.execute("START TRANSACTION READ ONLY")
            with contextlib.suppress(Exception):
                setup_cur.execute(f"SET SESSION MAX_EXECUTION_TIME = {timeout_ms}")
            with contextlib.suppress(Exception):
                setup_cur.execute(f"SET SESSION max_statement_time = {max(0.001, timeout):.3f}")
        finally:
            with contextlib.suppress(Exception):
                setup_cur.close()
        return self._exec_with_watchdog(driver_conn, raw.cursor(), sql, params, timeout, limit)

    def _snowflake_exec(
        self,
        raw: Any,
        sql: str,
        params: Sequence[Any] | dict[str, Any] | None,
        timeout: float,
        limit: int | None,
    ) -> tuple[list[tuple[Any, ...]], tuple[str, ...], bool]:
        driver_conn = getattr(raw, "driver_connection", raw)
        timeout_s = max(1, math.ceil(timeout))
        setup_cur = raw.cursor()
        try:
            with contextlib.suppress(Exception):
                setup_cur.execute(f"ALTER SESSION SET STATEMENT_TIMEOUT_IN_SECONDS = {timeout_s}")
        finally:
            with contextlib.suppress(Exception):
                setup_cur.close()
        return self._exec_with_watchdog(
            driver_conn,
            raw.cursor(),
            sql,
            params,
            timeout,
            limit,
            execute_kwargs={"timeout": timeout_s},
        )

    def _bigquery_exec(
        self,
        raw: Any,
        sql: str,
        params: Sequence[Any] | dict[str, Any] | None,
        timeout: float,
        limit: int | None,
    ) -> tuple[list[tuple[Any, ...]], tuple[str, ...], bool]:
        driver_conn = getattr(raw, "driver_connection", raw)
        cursor = raw.cursor()
        # google-cloud-bigquery DB-API defaults arraysize to 1 (1 row per HTTP page fetch).
        if hasattr(cursor, "arraysize"):
            target_page = min(limit + 1, 5_000) if (limit is not None and limit > 0) else 5_000
            with contextlib.suppress(Exception):
                cursor.arraysize = target_page
        execute_kwargs: dict[str, Any] | None = None
        try:
            bq_job = importlib.import_module("google.cloud.bigquery.job")
            execute_kwargs = {
                "job_config": bq_job.QueryJobConfig(job_timeout_ms=max(1_000, int(timeout * 1000)))
            }
        except ImportError:
            pass
        return self._exec_with_watchdog(
            driver_conn, cursor, sql, params, timeout, limit, execute_kwargs=execute_kwargs
        )

    def _duckdb_exec(
        self,
        raw: Any,
        sql: str,
        params: Sequence[Any] | dict[str, Any] | None,
        timeout: float,
        limit: int | None,
    ) -> tuple[list[tuple[Any, ...]], tuple[str, ...], bool]:
        driver_conn = getattr(raw, "driver_connection", raw)
        return self._exec_with_watchdog(driver_conn, raw.cursor(), sql, params, timeout, limit)

    def _mssql_exec(
        self,
        raw: Any,
        sql: str,
        params: Sequence[Any] | dict[str, Any] | None,
        timeout: float,
        limit: int | None,
    ) -> tuple[list[tuple[Any, ...]], tuple[str, ...], bool]:
        driver_conn = getattr(raw, "driver_connection", raw)
        timeout_ms = max(1, int(timeout * 1000))
        setup_cur = raw.cursor()
        try:
            with contextlib.suppress(Exception):
                setup_cur.execute(f"SET LOCK_TIMEOUT {timeout_ms}")
        finally:
            with contextlib.suppress(Exception):
                setup_cur.close()
        return self._exec_with_watchdog(driver_conn, raw.cursor(), sql, params, timeout, limit)

    def _oracle_exec(
        self,
        raw: Any,
        sql: str,
        params: Sequence[Any] | dict[str, Any] | None,
        timeout: float,
        limit: int | None,
    ) -> tuple[list[tuple[Any, ...]], tuple[str, ...], bool]:
        driver_conn = getattr(raw, "driver_connection", raw)
        setup_cur = raw.cursor()
        try:
            with contextlib.suppress(Exception):
                setup_cur.execute("SET TRANSACTION READ ONLY")
        finally:
            with contextlib.suppress(Exception):
                setup_cur.close()
        return self._exec_with_watchdog(driver_conn, raw.cursor(), sql, params, timeout, limit)

    def _warehouse_exec(
        self,
        raw: Any,
        sql: str,
        params: Sequence[Any] | dict[str, Any] | None,
        timeout: float,
        limit: int | None,
    ) -> tuple[list[tuple[Any, ...]], tuple[str, ...], bool]:
        driver_conn = getattr(raw, "driver_connection", raw)
        timeout_s = max(1, math.ceil(timeout))
        setup_cur = raw.cursor()
        try:
            if self.backend == "clickhouse":
                with contextlib.suppress(Exception):
                    setup_cur.execute(f"SET max_execution_time = {timeout_s}")
            elif self.backend == "trino":
                with contextlib.suppress(Exception):
                    setup_cur.execute(f"SET SESSION query_max_run_time = '{timeout_s}s'")
            elif self.backend == "databricks":
                with contextlib.suppress(Exception):
                    setup_cur.execute(f"SET STATEMENT_TIMEOUT = {timeout_s}")
        finally:
            with contextlib.suppress(Exception):
                setup_cur.close()
        return self._exec_with_watchdog(driver_conn, raw.cursor(), sql, params, timeout, limit)

    def explain_cost(
        self,
        sql: str,
        params: Sequence[Any] | dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> float | None:
        """Return PostgreSQL planner ``Total Cost`` via EXPLAIN (FORMAT JSON), else ``None``."""
        if self.backend != "postgresql":
            return None
        check_read_only(sql, dialect=self.dialect, forbidden_functions=self._forbidden)
        clean_sql = sql.rstrip().rstrip(";").rstrip()
        explain_sql = f"EXPLAIN (FORMAT JSON) {clean_sql}"
        timeout = timeout_s if timeout_s is not None else min(self.statement_timeout_s, 5.0)
        try:
            raw = self._engine.raw_connection()
        except Exception as exc:
            raise DatabaseError(f"could not connect to the database: {_first_line(exc)}") from exc
        try:
            rows, _cols, _trunc = self._postgres_exec(raw, explain_sql, params, timeout, limit=None)
        finally:
            try:
                raw.rollback()
            finally:
                raw.close()
        if not rows or not rows[0]:
            return None
        plan_payload = rows[0][0]
        if isinstance(plan_payload, str):
            import json

            plan_payload = json.loads(plan_payload)
        if isinstance(plan_payload, list) and plan_payload:
            top = plan_payload[0]
            if isinstance(top, dict) and isinstance(top.get("Plan"), dict):
                cost = top["Plan"].get("Total Cost")
                return float(cost) if isinstance(cost, (int, float)) else None
        return None

    def fetch(
        self,
        sql: str,
        params: Sequence[Any] | dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
        max_rows: int | None = None,
    ) -> QueryResult:
        """Run one read-only query and return its rows.

        Raises :class:`~mindzeval.errors.SQLGuardError` if the SQL is not a single
        read query, :class:`~mindzeval.errors.QueryTimeoutError` on timeout and
        :class:`~mindzeval.errors.DatabaseError` for any other failure.
        """
        check_read_only(
            sql,
            dialect=self.dialect,
            forbidden_functions=self._forbidden,
            allow_temp_pipelines=self._allow_temp_pipelines,
        )
        timeout = timeout_s if timeout_s is not None else self.statement_timeout_s
        limit = max_rows if max_rows is not None else self.max_rows

        try:
            raw = self._engine.raw_connection()
        except Exception as exc:
            raise DatabaseError(f"could not connect to the database: {_first_line(exc)}") from exc

        started = time.perf_counter()
        try:
            run_sql = sql
            if self._allow_temp_pipelines:
                parsed = [
                    s.sql(dialect=self.dialect)
                    for s in sqlglot.parse(sql, read=self.dialect)
                    if s is not None
                ]
                if len(parsed) > 1:
                    prefix_cur = raw.cursor()
                    try:
                        for prefix_stmt in parsed[:-1]:
                            prefix_cur.execute(prefix_stmt)
                    finally:
                        with contextlib.suppress(Exception):
                            prefix_cur.close()
                    run_sql = parsed[-1]

            if self.backend in ("postgresql", "redshift"):
                rows, columns, truncated = self._postgres_exec(raw, run_sql, params, timeout, limit)
            elif self.backend in ("mysql", "mariadb"):
                rows, columns, truncated = self._mysql_exec(raw, run_sql, params, timeout, limit)
            elif self.backend == "snowflake":
                rows, columns, truncated = self._snowflake_exec(
                    raw, run_sql, params, timeout, limit
                )
            elif self.backend == "bigquery":
                rows, columns, truncated = self._bigquery_exec(raw, run_sql, params, timeout, limit)
            elif self.backend == "duckdb":
                rows, columns, truncated = self._duckdb_exec(raw, run_sql, params, timeout, limit)
            elif self.backend == "mssql":
                rows, columns, truncated = self._mssql_exec(raw, run_sql, params, timeout, limit)
            elif self.backend == "oracle":
                rows, columns, truncated = self._oracle_exec(raw, run_sql, params, timeout, limit)
            elif self.backend in ("clickhouse", "trino", "databricks"):
                rows, columns, truncated = self._warehouse_exec(
                    raw, run_sql, params, timeout, limit
                )
            else:
                cursor = raw.cursor()
                try:
                    rows, columns, truncated = _run_sqlite(
                        raw.driver_connection, cursor, run_sql, params, timeout, max_rows=limit
                    )
                finally:
                    cursor.close()
        except QueryTimeoutError:
            raise
        except Exception as exc:
            if _is_timeout_exception(exc):
                raise QueryTimeoutError(f"the query ran longer than {timeout:g}s") from exc
            raise DatabaseError(_first_line(exc)) from exc
        finally:
            with contextlib.suppress(Exception):
                raw.rollback()
            raw.close()

        elapsed = (time.perf_counter() - started) * 1000.0
        return QueryResult(
            columns=columns, rows=rows, elapsed_ms=elapsed, sql=sql, truncated=truncated
        )

    def execute_write(
        self,
        sql: str,
        params: Sequence[Any] | dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> None:
        """Execute a statement inside an isolated writable sandbox connection."""
        if self._read_only:
            raise SQLGuardError(
                "execute_write() is disabled on read-only Database instances", "write"
            )
        timeout = timeout_s if timeout_s is not None else self.statement_timeout_s
        try:
            statements = [
                s.sql(dialect=self.dialect)
                for s in sqlglot.parse(sql, read=self.dialect)
                if s is not None
            ]
        except Exception as exc:
            raise SQLGuardError(
                f"the SQL could not be parsed: {_first_line(exc)}", "parse"
            ) from None
        if not statements:
            raise SQLGuardError("the SQL statement is empty", "empty")
        try:
            raw = self._engine.raw_connection()
        except Exception as exc:
            raise DatabaseError(f"could not connect to the database: {_first_line(exc)}") from exc
        driver_conn = getattr(raw, "driver_connection", raw)
        try:
            cur = raw.cursor()
            timed_out = False

            def _cancel() -> None:
                nonlocal timed_out
                timed_out = True
                _cancel_active_query(cur, driver_conn)

            timer = threading.Timer(timeout + 0.25, _cancel)
            timer.daemon = True
            timer.start()
            try:
                for stmt in statements:
                    if params and len(statements) == 1:
                        cur.execute(stmt, params)
                    else:
                        cur.execute(stmt)
                raw.commit()
            except Exception as exc:
                with contextlib.suppress(Exception):
                    raw.rollback()
                if timed_out or _is_timeout_exception(exc):
                    raise QueryTimeoutError(f"the query ran longer than {timeout:g}s") from exc
                raise DatabaseError(_first_line(exc)) from exc
            finally:
                timer.cancel()
                with contextlib.suppress(Exception):
                    cur.close()
        finally:
            raw.close()

    def close(self) -> None:
        self._engine.dispose()

    def __enter__(self) -> Database:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def _create_engine(url: str, *, read_only: bool = True) -> Engine:
    try:
        parsed = make_url(url)
    except ArgumentError:
        raise DatabaseError("the database URL is not valid") from None

    backend = parsed.get_backend_name()
    if backend == "sqlite":
        database = parsed.database or ""
        if not database or database == ":memory:":
            raise DatabaseError("an in-memory SQLite database has no data to evaluate; use a file")
        path = Path(database)
        if not path.is_file():
            raise DatabaseError(f"SQLite database file not found: {path}")
        mode = "ro" if read_only else "rwc"
        uri = f"{path.resolve().as_uri()}?mode={mode}"

        def connect() -> sqlite3.Connection:
            return sqlite3.connect(uri, uri=True, check_same_thread=False)

        return create_engine("sqlite://", creator=connect, poolclass=NullPool)

    connect_args: dict[str, Any] = {}
    if (
        backend in ("postgresql", "redshift", "mysql", "mariadb")
        and "connect_timeout" not in parsed.query
    ):
        connect_args["connect_timeout"] = 10
    elif backend == "duckdb" and read_only and parsed.database and parsed.database != ":memory:":
        connect_args["config"] = {"access_mode": "READ_ONLY"}

    hint = _INSTALL_HINTS.get(backend, f"mindzeval[{backend}]")
    try:
        return create_engine(url, pool_pre_ping=True, connect_args=connect_args)
    except ModuleNotFoundError as exc:
        if parsed.drivername == "postgresql":
            # SQLAlchemy 2.1+ defaults postgresql:// to 'psycopg' (v3), while
            # SQLAlchemy 2.0 defaults to 'psycopg2' (v2). If the default driver is
            # not found, try the alternate driver before raising an error.
            alternate = "postgresql+psycopg2" if exc.name == "psycopg" else "postgresql+psycopg"
            try:
                return create_engine(parsed.set(drivername=alternate), pool_pre_ping=True)
            except (NoSuchModuleError, ModuleNotFoundError):
                pass
        raise DatabaseError(
            f"the database driver '{exc.name}' is not installed; install '{hint}'"
        ) from None
    except NoSuchModuleError:
        raise DatabaseError(
            f"no driver installed for '{parsed.drivername}'; install '{hint}'"
        ) from None
    except AttributeError as exc:
        if backend == "snowflake" and "ORMSelectCompileState" in str(exc):
            raise DatabaseError(
                "snowflake-sqlalchemy is incompatible with SQLAlchemy >= 2.1; "
                "install 'SQLAlchemy>=2.0,<2.1' or 'mindzeval[snowflake]'"
            ) from None
        raise DatabaseError(
            f"could not initialize '{backend}' engine: {_first_line(exc)}"
        ) from None
    except Exception as exc:
        raise DatabaseError(
            f"could not connect to '{backend}' database: {_first_line(exc)}"
        ) from None


def _is_timeout_exception(exc: BaseException) -> bool:
    sqlstate = getattr(exc, "sqlstate", None) or getattr(exc, "pgcode", None)
    errno = getattr(exc, "errno", None)
    if errno is None and getattr(exc, "args", None) and isinstance(exc.args[0], int):
        errno = exc.args[0]
    msg = str(exc).lower()
    return (
        sqlstate == _PG_QUERY_CANCELED
        or type(exc).__name__ in ("QueryCanceled", "QueryCanceledError", "TimeoutError")
        or errno in (1317, 1969, 3024)
        or "canceling statement due to statement timeout" in msg
        or "cancelled by the client due to a timeout" in msg
        or "canceled by the client due to a timeout" in msg
        or "max_execution_time" in msg
        or "max_statement_time" in msg
        or "execution time limit" in msg
        or "statement_timeout" in msg
        or "query execution was interrupted" in msg
        or "query was interrupted" in msg
        or "sql execution canceled" in msg
        or "query_max_run_time" in msg
        or "lock request time out period exceeded" in msg
        or "interrupted" in msg
        or "statement reached its statement or warehouse timeout" in msg
        or "job execution timeout" in msg
        or "job_timeout_ms" in msg
        or "operation timed out" in msg
    )


def _accepts_kw(fn: Any, kw: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return kw in sig.parameters or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _cancel_active_query(cursor: Any, driver_conn: Any) -> None:
    """Best-effort query cancellation across Postgres, Snowflake, BigQuery, and DB-API drivers."""
    query_job = getattr(cursor, "query_job", None)
    if query_job is not None:
        job_cancel = getattr(query_job, "cancel", None)
        if callable(job_cancel):
            with contextlib.suppress(Exception):
                job_cancel()
            return
    sfqid = getattr(cursor, "sfqid", None)
    abort_fn = getattr(cursor, "abort_query", None)
    if sfqid and callable(abort_fn):
        with contextlib.suppress(Exception):
            abort_fn(sfqid)
        return
    for target in (cursor, driver_conn):
        for method_name in ("cancel", "interrupt"):
            fn = getattr(target, method_name, None)
            if callable(fn):
                with contextlib.suppress(Exception):
                    fn()
                return


def _run(
    cursor: Any,
    sql: str,
    params: Sequence[Any] | dict[str, Any] | None,
    *,
    max_rows: int | None = None,
    execute_kwargs: dict[str, Any] | None = None,
) -> tuple[list[tuple[Any, ...]], tuple[str, ...], bool]:
    # Drivers only interpolate placeholders when params are passed. Passing an
    # empty container would make literal '%' characters (LIKE '%x') fail.
    kwargs = {k: v for k, v in (execute_kwargs or {}).items() if _accepts_kw(cursor.execute, k)}
    if params:
        cursor.execute(sql, params, **kwargs)
    else:
        cursor.execute(sql, **kwargs)
    description = cursor.description or ()
    columns = tuple(str(d[0]) for d in description)
    truncated = False
    if description:
        if max_rows is not None and max_rows > 0:
            batch = cursor.fetchmany(max_rows + 1)
            if len(batch) > max_rows:
                truncated = True
                rows = [tuple(r) for r in batch[:max_rows]]
            else:
                rows = [tuple(r) for r in batch]
        else:
            rows = [tuple(r) for r in cursor.fetchall()]
    else:
        rows = []
    return rows, columns, truncated


def _run_sqlite(
    connection: Any,
    cursor: Any,
    sql: str,
    params: Sequence[Any] | dict[str, Any] | None,
    timeout: float,
    *,
    max_rows: int | None = None,
) -> tuple[list[tuple[Any, ...]], tuple[str, ...], bool]:
    deadline = time.monotonic() + timeout
    timed_out = False

    def check_deadline() -> int:
        nonlocal timed_out
        if time.monotonic() > deadline:
            timed_out = True
            return 1  # non-zero aborts the query inside SQLite C VM
        return 0

    def _interrupt_sqlite() -> None:
        nonlocal timed_out
        timed_out = True
        intr = getattr(connection, "interrupt", None)
        if callable(intr):
            with contextlib.suppress(Exception):
                intr()

    cursor.execute("PRAGMA query_only = ON")
    step_interval = 1_000 if timeout <= 5.0 else 10_000
    connection.set_progress_handler(check_deadline, step_interval)
    watchdog = threading.Timer(timeout + 0.15, _interrupt_sqlite)
    watchdog.daemon = True
    watchdog.start()
    try:
        return _run(cursor, sql, params, max_rows=max_rows)
    except sqlite3.OperationalError as exc:
        if timed_out:
            raise QueryTimeoutError(f"the query ran longer than {timeout:g}s") from exc
        raise
    finally:
        watchdog.cancel()
        connection.set_progress_handler(None, 0)


def _unique_names(columns: Sequence[str]) -> list[str]:
    counts: dict[str, int] = {}
    names: list[str] = []
    for column in columns:
        counts[column] = counts.get(column, 0) + 1
        names.append(column if counts[column] == 1 else f"{column}_{counts[column]}")
    return names


def _first_line(exc: BaseException) -> str:
    text = str(exc).strip()
    return text.splitlines()[0][:300] if text else type(exc).__name__
