"""Per-case isolated writable database sandboxes for CRUD and mutation evaluation.

Creates an ephemeral copy or cloned schema per case/reference run so concurrent
writes cannot leak across test cases or mutate the customer's seed database.
"""

from __future__ import annotations

import contextlib
import shutil
import sqlite3
import tempfile
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote_plus, unquote, urlencode

from sqlalchemy import create_engine
from sqlalchemy import inspect as sa_inspect
from sqlalchemy.engine import Engine, make_url

from mindzeval.db import Database
from mindzeval.errors import DatabaseError
from mindzeval.scoring.compare import Table
from mindzeval.sql.guard import dialect_from_url


def _quote_sql_ident(name: str, dialect: str | None) -> str:
    clean = name.replace('"', "").replace("`", "")
    if dialect in ("mysql", "mariadb", "bigquery"):
        return f"`{clean}`"
    return f'"{clean}"'


def discover_sandbox_tables(db: Database, requested: Sequence[str] = ()) -> list[str]:
    """Return concrete table names to track inside a sandbox (requested or reflected)."""
    if requested:
        return list(dict.fromkeys(t.strip().strip('"').strip("`") for t in requested if t.strip()))
    try:
        names = sa_inspect(db.engine).get_table_names()
        return sorted(n for n in names if not n.startswith("sqlite_"))
    except Exception:
        return []


def snapshot_tables(
    db: Database,
    tables: Sequence[str],
) -> dict[str, Table]:
    """Capture normalized row snapshots for ``tables`` using read-only queries."""
    snap: dict[str, Table] = {}
    for tbl in tables:
        if not tbl:
            continue
        qname = ".".join(_quote_sql_ident(part, db.dialect) for part in tbl.split(".") if part)
        res = db.fetch(f"SELECT * FROM {qname}", max_rows=db.max_rows)
        snap[tbl] = Table(res.columns, res.rows)
    return snap


@dataclass
class SandboxHandle:
    """An isolated writable database copy for one case or reference execution."""

    url: str
    backend: str
    dialect: str
    statement_timeout_s: float = 30.0
    max_rows: int | None = 25_000
    _temp_dir: tempfile.TemporaryDirectory[str] | None = field(default=None, repr=False)
    _admin_url: str | None = field(default=None, repr=False)
    _cleanup_sql: str | None = field(default=None, repr=False)
    _db: Database | None = field(default=None, repr=False)

    def database(self, *, read_only: bool = True) -> Database:
        """Open a :class:`~mindzeval.db.Database` pointing at this isolated sandbox."""
        return Database(
            self.url,
            statement_timeout_s=self.statement_timeout_s,
            dialect=self.dialect,
            max_rows=self.max_rows,
            read_only=read_only,
        )

    def snapshot(self, tables: Sequence[str]) -> dict[str, Table]:
        """Read-only snapshot of ``tables`` inside this sandbox."""
        with self.database(read_only=True) as db:
            return snapshot_tables(db, tables)

    def apply_mutation(self, sql: str) -> None:
        """Run reference mutation SQL cleanly inside this sandbox only."""
        with self.database(read_only=False) as db:
            db.execute_write(sql)

    def close(self) -> None:
        if self._db is not None:
            with contextlib.suppress(Exception):
                self._db.close()
            self._db = None
        if self._admin_url and self._cleanup_sql:
            engine: Engine | None = None
            try:
                engine = create_engine(self._admin_url)
                raw = engine.raw_connection()
                try:
                    cur = raw.cursor()
                    cur.execute(self._cleanup_sql)
                    with contextlib.suppress(Exception):
                        raw.commit()
                    cur.close()
                finally:
                    raw.close()
            except Exception:
                pass
            finally:
                if engine is not None:
                    with contextlib.suppress(Exception):
                        engine.dispose()
        if self._temp_dir is not None:
            with contextlib.suppress(Exception):
                self._temp_dir.cleanup()
            self._temp_dir = None

    def __enter__(self) -> SandboxHandle:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()


def create_sandbox(
    source_url: str,
    *,
    mode: str = "copy",
    tables: Sequence[str] = (),
    statement_timeout_s: float = 30.0,
    max_rows: int | None = 25_000,
) -> SandboxHandle:
    """Provision an isolated writable clone of ``source_url`` for one test run."""
    parsed = make_url(source_url)
    backend = parsed.get_backend_name()
    dialect = dialect_from_url(backend) or backend

    if backend == "sqlite":
        return _create_sqlite_sandbox(
            parsed.database or "", dialect=dialect, timeout=statement_timeout_s, max_rows=max_rows
        )
    if backend == "duckdb":
        return _create_duckdb_sandbox(
            parsed.database or "", dialect=dialect, timeout=statement_timeout_s, max_rows=max_rows
        )
    if backend == "postgresql":
        return _create_pg_schema_sandbox(
            source_url,
            tables=tables,
            dialect=dialect,
            timeout=statement_timeout_s,
            max_rows=max_rows,
        )
    if backend in ("mysql", "mariadb"):
        return _create_mysql_db_sandbox(
            source_url,
            tables=tables,
            dialect=dialect,
            timeout=statement_timeout_s,
            max_rows=max_rows,
        )
    raise DatabaseError(
        f"isolated sandbox mode '{mode}' is not supported for backend '{backend}' yet "
        "(supported: sqlite, duckdb, postgresql, mysql, mariadb)"
    )


def _create_sqlite_sandbox(
    src_path: str, *, dialect: str, timeout: float, max_rows: int | None
) -> SandboxHandle:
    source = Path(src_path)
    if not source.is_file():
        raise DatabaseError(f"SQLite sandbox source database not found: {source}")
    tmp = tempfile.TemporaryDirectory(prefix="mz_sbx_sqlite_")
    dest = Path(tmp.name) / source.name
    src_conn = sqlite3.connect(f"{source.resolve().as_uri()}?mode=ro", uri=True)
    dst_conn = sqlite3.connect(dest)
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()
    return SandboxHandle(
        url=f"sqlite:///{dest}",
        backend="sqlite",
        dialect=dialect,
        statement_timeout_s=timeout,
        max_rows=max_rows,
        _temp_dir=tmp,
    )


def _create_duckdb_sandbox(
    src_path: str, *, dialect: str, timeout: float, max_rows: int | None
) -> SandboxHandle:
    if not src_path or src_path == ":memory:":
        tmp = tempfile.TemporaryDirectory(prefix="mz_sbx_duck_")
        dest = Path(tmp.name) / "sandbox.duckdb"
        return SandboxHandle(
            url=f"duckdb:///{dest}",
            backend="duckdb",
            dialect=dialect,
            statement_timeout_s=timeout,
            max_rows=max_rows,
            _temp_dir=tmp,
        )
    source = Path(src_path)
    if not source.is_file():
        raise DatabaseError(f"DuckDB sandbox source database not found: {source}")
    tmp = tempfile.TemporaryDirectory(prefix="mz_sbx_duck_")
    dest = Path(tmp.name) / source.name
    shutil.copy2(source, dest)
    return SandboxHandle(
        url=f"duckdb:///{dest}",
        backend="duckdb",
        dialect=dialect,
        statement_timeout_s=timeout,
        max_rows=max_rows,
        _temp_dir=tmp,
    )


def _with_pg_search_path(url: str, schema: str) -> str:
    base, _, query_str = url.partition("?")
    params = parse_qs(query_str, keep_blank_values=True)
    flat: list[tuple[str, str]] = []
    saw_options = False
    opt_val = f"-csearch_path={schema},public"
    for key, vals in params.items():
        if key == "options":
            saw_options = True
            flat.append(("options", f"{vals[-1]} {opt_val}".strip()))
        else:
            for v in vals:
                flat.append((key, v))
    if not saw_options:
        flat.append(("options", opt_val))
    encoded = "&".join(f"{quote_plus(unquote(k))}={quote_plus(unquote(v))}" for k, v in flat)
    return f"{base}?{encoded}" if encoded else base


def _create_pg_schema_sandbox(
    source_url: str,
    *,
    tables: Sequence[str],
    dialect: str,
    timeout: float,
    max_rows: int | None,
) -> SandboxHandle:
    schema_name = f"mz_sbx_{uuid.uuid4().hex[:12]}"
    engine = create_engine(source_url)
    try:
        table_list = list(tables) or sorted(sa_inspect(engine).get_table_names())
        raw = engine.raw_connection()
        try:
            cur = raw.cursor()
            cur.execute(f'CREATE SCHEMA "{schema_name}"')
            for tbl in table_list:
                bare = tbl.split(".")[-1].replace('"', "")
                src_ref = ".".join(f'"{p.replace(chr(34), "")}"' for p in tbl.split("."))
                dst_ref = f'"{schema_name}"."{bare}"'
                cur.execute(f"CREATE TABLE {dst_ref} (LIKE {src_ref} INCLUDING ALL)")
                cur.execute(f"INSERT INTO {dst_ref} SELECT * FROM {src_ref}")
            raw.commit()
            cur.close()
        finally:
            raw.close()
    finally:
        engine.dispose()

    return SandboxHandle(
        url=_with_pg_search_path(source_url, schema_name),
        backend="postgresql",
        dialect=dialect,
        statement_timeout_s=timeout,
        max_rows=max_rows,
        _admin_url=source_url,
        _cleanup_sql=f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE',
    )


def _create_mysql_db_sandbox(
    source_url: str,
    *,
    tables: Sequence[str],
    dialect: str,
    timeout: float,
    max_rows: int | None,
) -> SandboxHandle:
    parsed = make_url(source_url)
    src_db = parsed.database
    if not src_db:
        raise DatabaseError("MySQL/MariaDB sandbox requires a database name in the URL")
    sbx_db = f"mz_sbx_{uuid.uuid4().hex[:12]}"
    engine = create_engine(source_url)
    try:
        table_list = list(tables) or sorted(sa_inspect(engine).get_table_names())
        raw = engine.raw_connection()
        try:
            cur = raw.cursor()
            cur.execute(f"CREATE DATABASE `{sbx_db}`")
            for tbl in table_list:
                bare = tbl.split(".")[-1].replace("`", "")
                cur.execute(f"CREATE TABLE `{sbx_db}`.`{bare}` LIKE `{src_db}`.`{bare}`")
                cur.execute(f"INSERT INTO `{sbx_db}`.`{bare}` SELECT * FROM `{src_db}`.`{bare}`")
            with contextlib.suppress(Exception):
                raw.commit()
            cur.close()
        finally:
            raw.close()
    finally:
        engine.dispose()

    sbx_url = parsed.set(database=sbx_db).render_as_string(hide_password=False)
    if parsed.query:
        sbx_url = f"{sbx_url.split('?', 1)[0]}?{urlencode(list(parsed.query.items()))}"
    return SandboxHandle(
        url=sbx_url,
        backend=parsed.get_backend_name(),
        dialect=dialect,
        statement_timeout_s=timeout,
        max_rows=max_rows,
        _admin_url=source_url,
        _cleanup_sql=f"DROP DATABASE IF EXISTS `{sbx_db}`",
    )
