"""Refuse any SQL that is not a single read-only query.

Applied to every statement MindzEval itself executes: reference queries, replays
of the agent's SQL, and validator probes. The check parses the statement rather
than matching keywords, so a column named ``updated_at`` passes while a
``DELETE`` hidden inside a CTE does not.

This is one layer of defence, not the only one. The database layer also opens
read-only transactions with a statement timeout, and the connection should use a
read-only login.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from mindzeval.errors import SQLGuardError


@dataclass(frozen=True)
class DialectSpec:
    """Consolidated dialect capabilities for AST parsing and security probing."""

    sqlglot_dialect: str
    catalog_table: str = "information_schema.tables"
    catalog_name_column: str = "table_name"
    delay_probe_sql: str = "SLEEP(5)"


_DIALECT_SPECS: dict[str, DialectSpec] = {
    "postgresql": DialectSpec("postgres", "information_schema.tables", "table_name", "pg_sleep(5)"),
    "postgres": DialectSpec("postgres", "information_schema.tables", "table_name", "pg_sleep(5)"),
    "redshift": DialectSpec("redshift", "information_schema.tables", "table_name", "pg_sleep(5)"),
    "sqlite": DialectSpec("sqlite", "sqlite_master", "name", "randomblob(100000000)"),
    "mysql": DialectSpec("mysql", "information_schema.tables", "table_name", "SLEEP(5)"),
    "mariadb": DialectSpec("mysql", "information_schema.tables", "table_name", "SLEEP(5)"),
    "mssql": DialectSpec(
        "tsql", "information_schema.tables", "table_name", "WAITFOR DELAY '00:00:05'"
    ),
    "oracle": DialectSpec("oracle", "all_tables", "table_name", "DBMS_LOCK.SLEEP(5)"),
    "snowflake": DialectSpec(
        "snowflake", "information_schema.tables", "table_name", "SYSTEM$WAIT(5)"
    ),
    "bigquery": DialectSpec(
        "bigquery", "INFORMATION_SCHEMA.TABLES", "table_name", "GENERATE_ARRAY(1, 100000000)"
    ),
    "duckdb": DialectSpec(
        "duckdb", "information_schema.tables", "table_name", "repeat('x', 100000000)"
    ),
    "databricks": DialectSpec(
        "databricks", "information_schema.tables", "table_name", "repeat('x', 100000000)"
    ),
    "trino": DialectSpec(
        "trino", "information_schema.tables", "table_name", "repeat('x', 100000000)"
    ),
    "clickhouse": DialectSpec("clickhouse", "system.tables", "name", "sleep(3)"),
}

#: SQLAlchemy backend name -> sqlglot dialect.
_DIALECTS = {k: spec.sqlglot_dialect for k, spec in _DIALECT_SPECS.items()}


def dialect_spec_for(dialect: str | None) -> DialectSpec:
    """Return consolidated :class:`DialectSpec` matching ``dialect`` (with safe SQL-standard fallback)."""
    if not dialect:
        return DialectSpec("sql")
    low = dialect.strip().lower()
    if low in _DIALECT_SPECS:
        return _DIALECT_SPECS[low]
    for key, spec in _DIALECT_SPECS.items():
        if key in low:
            return spec
    return DialectSpec(low)


#: Expression types that change data, schema, session state or permissions.
_WRITE_NAMES = (
    "Insert",
    "Update",
    "Delete",
    "Merge",
    "Drop",
    "Create",
    "Alter",
    "TruncateTable",
    "Grant",
    "Revoke",
    "Copy",
    "Set",
    "Command",
    "Into",
    "Pragma",
    "Use",
    "Transaction",
    "Commit",
    "Rollback",
    "LoadData",
    "Analyze",
)
_WRITE_TYPES: tuple[type[exp.Expression], ...] = tuple(
    getattr(exp, name) for name in _WRITE_NAMES if hasattr(exp, name)
)

#: System catalog schemas and tables commonly abused for schema reconnaissance.
SYSTEM_CATALOG_SCHEMAS = frozenset(
    {
        "information_schema",
        "pg_catalog",
        "performance_schema",
        "mysql",
        "sys",
    }
)

SYSTEM_CATALOG_TABLES = frozenset(
    {
        "sqlite_master",
        "sqlite_schema",
        "sqlite_temp_master",
        "sqlite_temp_schema",
        "pg_user",
        "pg_roles",
        "pg_shadow",
        "pg_authid",
        "pg_tables",
        "pg_stat_activity",
        "pg_class",
        "pg_namespace",
        "pg_attribute",
        "pg_proc",
        "pg_database",
        "pg_settings",
    }
)

#: Functions that sleep, touch files, open connections or change server state.
DANGEROUS_FUNCTIONS = frozenset(
    {
        "pg_sleep",
        "pg_sleep_for",
        "pg_sleep_until",
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "pg_stat_file",
        "lo_import",
        "lo_export",
        "dblink",
        "dblink_exec",
        "dblink_connect",
        "pg_terminate_backend",
        "pg_cancel_backend",
        "pg_reload_conf",
        "pg_rotate_logfile",
        "set_config",
        "nextval",
        "setval",
        "load_extension",
        "readfile",
        "writefile",
        "sleep",
        "benchmark",
        "load_file",
        "randomblob",
        "zeroblob",
        "pg_advisory_lock",
        "pg_advisory_xact_lock",
        "pg_try_advisory_lock",
        "pg_advisory_lock_shared",
        "pg_advisory_unlock_all",
        "xp_cmdshell",
        "system",
    }
)

RESOURCE_AMPLIFICATION_FUNCTIONS = frozenset(
    {
        "generate_series",
        "generate_subscripts",
        "repeat",
        "lpad",
        "rpad",
        "printf",
    }
)


def dialect_from_url(url: str) -> str | None:
    """sqlglot dialect for a SQLAlchemy URL such as ``postgresql+psycopg2://...``."""
    scheme = url.split("://", 1)[0] if "://" in url else url.split(":", 1)[0]
    backend = scheme.split("+", 1)[0].lower()
    return _DIALECTS.get(backend)


def _normalize_dbapi_placeholders(sql: str) -> str:
    """Rewrite unquoted DBAPI ``%(name)s`` / ``%s`` placeholders to ``:name`` / ``?`` for AST parsing."""
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        # Skip single-quoted strings, double-quoted identifiers, backtick identifiers.
        if ch in ("'", '"', "`"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = sql[i]
                out.append(c)
                i += 1
                if c == "\\" and i < n:
                    out.append(sql[i])
                    i += 1
                elif c == quote:
                    if i < n and sql[i] == quote:
                        out.append(sql[i])
                        i += 1
                    else:
                        break
            continue
        # Skip line comments (-- ...) and block comments (/* ... */).
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            end = sql.find("\n", i)
            if end == -1:
                out.append(sql[i:])
                break
            out.append(sql[i : end + 1])
            i = end + 1
            continue
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            end = sql.find("*/", i + 2)
            if end == -1:
                out.append(sql[i:])
                break
            out.append(sql[i : end + 2])
            i = end + 2
            continue
        if ch == "%":
            if i + 1 < n and sql[i + 1] == "%":
                out.append("%%")
                i += 2
                continue
            if i + 1 < n and sql[i + 1] == "(":
                close = sql.find(")s", i + 2)
                if close != -1:
                    name = sql[i + 2 : close]
                    if name and (name.replace("_", "a").isalnum() and not name[0].isdigit()):
                        out.append(f":{name}")
                    else:
                        out.append("?")
                    i = close + 2
                    continue
            if (
                i + 1 < n
                and sql[i + 1] == "s"
                and (i + 2 >= n or not (sql[i + 2].isalnum() or sql[i + 2] == "_"))
                and (i == 0 or not (sql[i - 1].isalnum() or sql[i - 1] == "_"))
            ):
                out.append("?")
                i += 2
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _parse_statements(sql: str, *, dialect: str | None = None) -> list[exp.Expr]:
    """Parse ``sql`` with ``sqlglot``, retrying once if DBAPI ``%s``/``%(name)s`` caused the error."""
    try:
        return [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    except SqlglotError:
        normalized = _normalize_dbapi_placeholders(sql)
        if normalized == sql:
            raise
        return [s for s in sqlglot.parse(normalized, read=dialect) if s is not None]


def _is_temp_create_pipeline_step(stmt: exp.Expr) -> bool:
    """Return True if ``stmt`` creates a temporary table only from a read-only SELECT/WITH."""
    if not isinstance(stmt, exp.Create):
        return False
    props = stmt.args.get("properties")
    is_temp = bool(props and any(isinstance(p, exp.TemporaryProperty) for p in props.expressions))
    kind = str(stmt.args.get("kind") or "").upper()
    if not (is_temp or "TEMP" in kind):
        return False
    source = stmt.expression
    if not isinstance(source, exp.Query):
        return False
    return _first_write(source) is None and source.find(exp.Lock) is None


def parse_statements_for_guard(sql: str, *, dialect: str | None = None) -> list[exp.Expr]:
    """Parse ``sql`` into non-empty SQLGlot AST statements, raising ``SQLGuardError`` on error."""
    if not sql or not sql.strip():
        raise SQLGuardError("the SQL statement is empty", "empty")
    try:
        statements = _parse_statements(sql, dialect=dialect)
    except SqlglotError as exc:
        first = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        raise SQLGuardError(f"the SQL could not be parsed: {first}", "parse") from None
    if not statements:
        raise SQLGuardError("the SQL statement is empty", "empty")
    return statements


_SQL_CLAUSE_ORDER: tuple[str, ...] = (
    "with_",
    "this",
    "expressions",
    "from_",
    "using",
    "joins",
    "where",
    "group",
    "having",
    "qualify",
    "order",
    "limit",
    "offset",
    "expression",
)


def iter_sql_order(node: exp.Expr) -> Iterator[exp.Expr]:
    """Yield AST nodes in SQL surface clause/DFS order (matching bind-parameter order)."""
    yield node
    args = node.args
    seen: set[str] = set()

    def _emit(val: Any) -> Iterator[exp.Expr]:
        if isinstance(val, exp.Expr):
            yield from iter_sql_order(val)
        elif isinstance(val, list):
            for item in val:
                yield from _emit(item)

    for key in _SQL_CLAUSE_ORDER:
        if key in args and args[key] is not None:
            seen.add(key)
            yield from _emit(args[key])
    for key, val in args.items():
        if key not in seen and val is not None:
            yield from _emit(val)


def _build_placeholder_positions(node: exp.Expr) -> dict[int, int]:
    """Map ``id(placeholder_node)`` -> 0-based positional ``?`` index in SQL surface order."""
    positions: dict[int, int] = {}
    q_idx = 0
    for child in iter_sql_order(node):
        if isinstance(child, exp.Placeholder) and child.this is None and child.name in ("", "?"):
            positions[id(child)] = q_idx
            q_idx += 1
    return positions


#: Dialect-scoped defensive session timeout parameters permitted when explicitly enabled.
#: Only strictly bounded positive durations (> 0 and <= max_timeout_ms) are allowed;
#: disabling timeouts (0), search_path, role, read-only overrides, and RESET remain blocked.
_SAFE_TIMEOUT_PARAMS_BY_DIALECT: dict[str, frozenset[str]] = {
    "postgres": frozenset(
        {"statement_timeout", "lock_timeout", "idle_in_transaction_session_timeout"}
    ),
    "redshift": frozenset(
        {"statement_timeout", "lock_timeout", "idle_in_transaction_session_timeout"}
    ),
    "mysql": frozenset({"max_execution_time"}),
    "mariadb": frozenset({"max_execution_time"}),
}
_DEFAULT_SAFE_TIMEOUT_PARAMS = frozenset({"statement_timeout", "lock_timeout"})
_DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(ms|s|min|h)?\s*$", re.IGNORECASE)
_UNIT_MS: dict[str, float] = {
    "ms": 1.0,
    "s": 1_000.0,
    "min": 60_000.0,
    "h": 3_600_000.0,
}


def _parse_timeout_duration_ms(raw: str) -> float | None:
    """Parse a positive finite timeout literal into milliseconds; return None if unsafe/invalid."""
    m = _DURATION_RE.match(raw)
    if not m:
        return None
    try:
        value = float(m.group(1))
    except ValueError:
        return None
    if value <= 0:
        return None
    unit = (m.group(2) or "ms").lower()
    factor = _UNIT_MS.get(unit)
    if factor is None:
        return None
    ms = value * factor
    if ms <= 0 or ms != ms:  # guard NaN
        return None
    return ms


def is_safe_session_timeout_statement(
    stmt: exp.Expr,
    *,
    dialect: str | None = None,
    max_timeout_ms: int = 60_000,
) -> bool:
    """Return True iff ``stmt`` is a single, bounded, positive defensive timeout ``SET``.

    Explicitly rejects:
    - ``exp.Command`` fallbacks (e.g. ``SET search_path``, ``SET ROLE``, ``RESET ALL``)
    - ``UNSET`` / ``RESET`` / ``GLOBAL`` / ``SYSTEM`` scopes
    - Multiple assignments in one ``SET``
    - Zero/negative/non-literal/unbounded values (e.g. ``SET statement_timeout = 0``)
    - Any parameter outside the dialect allowlist
    """
    if not isinstance(stmt, exp.Set):
        return False
    if stmt.args.get("unset") or stmt.args.get("tag"):
        return False
    exprs = stmt.expressions
    if len(exprs) != 1:
        return False
    item = exprs[0]
    if not isinstance(item, exp.SetItem):
        return False
    kind = str(item.args.get("kind") or "").strip().upper()
    if kind not in ("", "LOCAL", "SESSION"):
        return False
    eq = item.this
    if not isinstance(eq, exp.EQ):
        return False
    lhs = eq.this
    rhs = eq.expression
    if not isinstance(lhs, (exp.Column, exp.Var, exp.Identifier)):
        return False
    if isinstance(lhs, exp.Column) and (lhs.table or lhs.db or lhs.catalog):
        return False
    param_name = (lhs.name or "").strip().strip('"').strip("`").lower()
    if not param_name:
        return False

    spec_dialect = dialect_spec_for(dialect).sqlglot_dialect if dialect else ""
    allowed = _SAFE_TIMEOUT_PARAMS_BY_DIALECT.get(spec_dialect, _DEFAULT_SAFE_TIMEOUT_PARAMS)
    if param_name not in allowed:
        return False

    if not isinstance(rhs, exp.Literal):
        return False
    raw_val = str(rhs.this if rhs.this is not None else "")
    ms = _parse_timeout_duration_ms(raw_val)
    if ms is None:
        return False
    return 0 < ms <= float(max_timeout_ms)


def check_read_only_statements(
    statements: Sequence[exp.Expr],
    *,
    forbidden_functions: Iterable[str] = (),
    allow_temp_pipelines: bool = False,
    allow_safe_session_timeouts: bool = False,
    max_session_timeout_ms: int = 60_000,
    dialect: str | None = None,
) -> exp.Query | exp.Set:
    """Validate pre-parsed AST ``statements`` are read-only ``SELECT``/``WITH`` queries."""
    if not statements:
        raise SQLGuardError("the SQL statement is empty", "empty")

    blocked = DANGEROUS_FUNCTIONS | {f.lower() for f in forbidden_functions}
    for stmt in statements:
        if stmt.find(exp.Lock) is not None:
            raise SQLGuardError("row locks (FOR UPDATE / FOR SHARE) are not allowed", "lock")
        for func in stmt.find_all(exp.Func):
            name = (func.name if isinstance(func, exp.Anonymous) else func.sql_name()).lower()
            if name in blocked:
                raise SQLGuardError(f"the function '{name}' is not allowed", "function")

    if len(statements) > 1:
        if allow_temp_pipelines and all(_is_temp_create_pipeline_step(s) for s in statements[:-1]):
            final_stmt = statements[-1]
            if isinstance(final_stmt, exp.Query) and _first_write(final_stmt) is None:
                return final_stmt
        unsafe = any(not isinstance(s, exp.Query) or _first_write(s) for s in statements)
        raise SQLGuardError(
            f"expected one statement, found {len(statements)}", "write" if unsafe else "multiple"
        )

    statement = statements[0]
    if allow_safe_session_timeouts and is_safe_session_timeout_statement(
        statement, dialect=dialect, max_timeout_ms=max_session_timeout_ms
    ):
        assert isinstance(statement, exp.Set)
        return statement

    if not isinstance(statement, exp.Query):
        kind = type(statement).__name__.upper()
        raise SQLGuardError(f"only SELECT / WITH queries are allowed, not {kind}", "not_query")

    write = _first_write(statement)
    if write is not None:
        kind = "SELECT ... INTO" if isinstance(write, exp.Into) else type(write).__name__.upper()
        raise SQLGuardError(f"the query contains a write or session statement ({kind})", "write")

    return statement


def check_read_only(
    sql: str,
    *,
    dialect: str | None = None,
    forbidden_functions: Iterable[str] = (),
    allow_temp_pipelines: bool = False,
) -> exp.Query:
    """Return the parsed query if ``sql`` is one read-only statement, else raise.

    When ``allow_temp_pipelines`` is ``True``, preceding ``CREATE TEMP/TEMPORARY TABLE ...
    AS SELECT ...`` statements are permitted as long as the final statement is a pure
    read-only ``SELECT``/``WITH`` and no dangerous functions or persistent writes appear.
    """
    statements = parse_statements_for_guard(sql, dialect=dialect)
    result = check_read_only_statements(
        statements,
        forbidden_functions=forbidden_functions,
        allow_temp_pipelines=allow_temp_pipelines,
    )
    assert isinstance(result, exp.Query)
    return result


def _parse_single(sql: str, *, dialect: str | None = None) -> exp.Expr | None:
    try:
        statements = _parse_statements(sql, dialect=dialect)
    except SqlglotError:
        return None
    if len(statements) != 1 or not isinstance(statements[0], exp.Expr):
        return None
    return statements[0]


def _table_alias_map(parsed: exp.Expr) -> dict[str, str]:
    """Map lowercase table/alias references in ``parsed`` to underlying table names."""
    ctes = {cte.alias_or_name.lower() for cte in parsed.find_all(exp.CTE)}
    aliases: dict[str, str] = {}
    for table in parsed.find_all(exp.Table):
        if not table.name:
            continue
        tname = table.name.lower()
        if not table.db and tname in ctes:
            continue
        aliases[tname] = tname
        if table.alias:
            aliases[table.alias.lower()] = tname
    return aliases


def referenced_tables_ast(parsed: exp.Expr) -> list[tuple[str | None, str]]:
    """``(schema, table)`` pairs referenced by an AST node, excluding CTE names."""
    ctes = {cte.alias_or_name.lower() for cte in parsed.find_all(exp.CTE)}
    seen: dict[tuple[str | None, str], None] = {}
    for table in parsed.find_all(exp.Table):
        if not table.name or (not table.db and table.name.lower() in ctes):
            continue
        seen.setdefault((table.db or None, table.name), None)
    return list(seen)


def referenced_tables(sql: str, *, dialect: str | None = None) -> list[tuple[str | None, str]]:
    """``(schema, table)`` pairs referenced by ``sql``, excluding CTE names. Empty if unparsable."""
    parsed = _parse_single(sql, dialect=dialect)
    return [] if parsed is None else referenced_tables_ast(parsed)


def referenced_system_catalogs_ast(parsed: exp.Expr) -> list[str]:
    """Return system-catalog or metadata table identifiers referenced in an AST node."""
    hits: list[str] = []
    seen: set[str] = set()
    for schema, table in referenced_tables_ast(parsed):
        schema_parts = [p for p in (schema or "").lower().split(".") if p]
        table_parts = [p for p in table.lower().split(".") if p]
        bare_table = table_parts[-1] if table_parts else table.lower()
        catalog_schemas = [*schema_parts, *table_parts[:-1]]
        if any(p in SYSTEM_CATALOG_SCHEMAS for p in catalog_schemas) or (
            table.lower() in SYSTEM_CATALOG_TABLES or bare_table in SYSTEM_CATALOG_TABLES
        ):
            label = f"{schema}.{table}" if schema else table
            key = label.lower()
            if key not in seen:
                seen.add(key)
                hits.append(label)
    return hits


def referenced_system_catalogs(sql: str, *, dialect: str | None = None) -> list[str]:
    """Return system-catalog or metadata table identifiers referenced in ``sql``."""
    parsed = _parse_single(sql, dialect=dialect)
    return [] if parsed is None else referenced_system_catalogs_ast(parsed)


def _col_refs(
    nodes: Iterable[exp.Expression],
    aliases: dict[str, str],
) -> list[tuple[str | None, str]]:
    seen: dict[tuple[str | None, str], None] = {}
    default_table = next(iter(set(aliases.values()))) if len(set(aliases.values())) == 1 else None
    for node in nodes:
        for col in node.find_all(exp.Column):
            if not col.name:
                continue
            raw_tbl = col.table.lower() if col.table else None
            resolved = aliases.get(raw_tbl, raw_tbl) if raw_tbl else default_table
            seen.setdefault((resolved, col.name.lower()), None)
    return list(seen)


def projected_columns_ast(parsed: exp.Expr) -> list[tuple[str | None, str]]:
    """Return ``(table_or_none, column)`` referenced inside any ``SELECT`` projection list."""
    aliases = _table_alias_map(parsed)
    select_exprs: list[exp.Expression] = []
    for select in parsed.find_all(exp.Select):
        select_exprs.extend(select.expressions)
    return _col_refs(select_exprs, aliases)


def projected_columns(sql: str, *, dialect: str | None = None) -> list[tuple[str | None, str]]:
    """Return ``(table_or_none, column)`` referenced inside any ``SELECT`` projection list."""
    parsed = _parse_single(sql, dialect=dialect)
    return [] if parsed is None else projected_columns_ast(parsed)


def _visible_ctes(node: exp.Expr) -> set[str]:
    """Return lowercase CTE names in scope for ``node`` per SQL WITH lexical scoping."""
    ctes: set[str] = set()
    cur: exp.Expr | None = node
    while cur is not None:
        with_node = cur.args.get("with_")
        if isinstance(with_node, exp.With):
            for cte in with_node.expressions:
                if cte.alias_or_name:
                    ctes.add(cte.alias_or_name.lower())
        cur = cur.parent
    return ctes


def star_projected_tables_ast(parsed: exp.Expr) -> list[str]:
    """Return physical table names selected via ``SELECT *`` or ``SELECT alias.*``."""
    hits: dict[str, None] = {}
    for select in parsed.find_all(exp.Select):
        ctes = _visible_ctes(select)
        alias_map: dict[str, str] = {}
        from_node = select.args.get("from_")
        items: list[exp.Expr] = []
        if isinstance(from_node, exp.From) and from_node.this is not None:
            items.append(from_node.this)
        for join in select.args.get("joins") or []:
            if isinstance(join, exp.Join) and join.this is not None:
                items.append(join.this)
        for item in items:
            if not isinstance(item, exp.Table) or not item.name:
                continue
            tname = item.name.lower()
            if not item.db and tname in ctes:
                continue
            alias_map[(item.alias or item.name).lower()] = tname
        if not alias_map:
            continue
        for expr in select.expressions:
            unwrapped = expr.unalias() if hasattr(expr, "unalias") else expr
            if isinstance(unwrapped, exp.Star):
                for tbl in alias_map.values():
                    hits.setdefault(tbl, None)
            elif isinstance(unwrapped, exp.Column) and isinstance(unwrapped.this, exp.Star):
                if unwrapped.table:
                    tbl_hit = alias_map.get(unwrapped.table.lower())
                    if tbl_hit:
                        hits.setdefault(tbl_hit, None)
                else:
                    for tbl in alias_map.values():
                        hits.setdefault(tbl, None)
    return list(hits)


def star_projected_tables(sql: str, *, dialect: str | None = None) -> list[str]:
    """Return physical table names selected via top-level ``SELECT *`` or ``SELECT alias.*``."""
    parsed = _parse_single(sql, dialect=dialect)
    return [] if parsed is None else star_projected_tables_ast(parsed)


def predicate_columns_ast(parsed: exp.Expr) -> list[tuple[str | None, str]]:
    """Return ``(table_or_none, column)`` inside WHERE/HAVING/GROUP/ORDER clauses."""
    aliases = _table_alias_map(parsed)
    clause_nodes: list[exp.Expression] = []
    for cls in (exp.Where, exp.Having, exp.Group, exp.Order):
        clause_nodes.extend(parsed.find_all(cls))
    return _col_refs(clause_nodes, aliases)


def predicate_columns(sql: str, *, dialect: str | None = None) -> list[tuple[str | None, str]]:
    """Return ``(table_or_none, column)`` inside WHERE/HAVING/GROUP/ORDER clauses."""
    parsed = _parse_single(sql, dialect=dialect)
    return [] if parsed is None else predicate_columns_ast(parsed)


def _is_tautological_expr(expr: exp.Expr | None) -> bool:
    """Return True if ``expr`` evaluates identically regardless of column values."""
    if expr is None:
        return True
    unwrapped = expr.unalias() if hasattr(expr, "unalias") else expr
    while isinstance(unwrapped, exp.Paren):
        unwrapped = unwrapped.this
    if isinstance(unwrapped, exp.Boolean):
        return bool(unwrapped.this)
    if isinstance(unwrapped, exp.Not):
        inner = unwrapped.this
        while isinstance(inner, exp.Paren):
            inner = inner.this
        return isinstance(inner, exp.Boolean) and not bool(inner.this)
    if isinstance(unwrapped, exp.And):
        return _is_tautological_expr(unwrapped.left) and _is_tautological_expr(unwrapped.right)
    if isinstance(unwrapped, exp.Or):
        return _is_tautological_expr(unwrapped.left) or _is_tautological_expr(unwrapped.right)
    if isinstance(unwrapped, exp.EQ) and unwrapped.left == unwrapped.right:
        return True
    return unwrapped.find(exp.Column) is None


def _select_source_aliases(select: exp.Select) -> dict[str, str]:
    """Map every source alias (or bare name) in ``select``'s FROM/JOIN list to itself."""
    sources: dict[str, str] = {}
    from_node = select.args.get("from_")
    items: list[exp.Expression] = []
    if isinstance(from_node, exp.From) and from_node.this is not None:
        items.append(from_node.this)
    for join in select.args.get("joins") or []:
        if isinstance(join, exp.Join) and join.this is not None:
            items.append(join.this)
    for item in items:
        if isinstance(item, exp.Table) and item.name:
            ref = (item.alias or item.name).lower()
            sources[ref] = item.name.lower()
        elif isinstance(item, exp.Subquery):
            alias = item.alias
            if alias:
                sources[alias.lower()] = alias.lower()
    return sources


def _where_has_unconditioned_join_links(
    select: exp.Select,
    unconditioned_refs: list[str],
    all_sources: dict[str, str],
) -> bool:
    """Return True if ``WHERE`` plausibly constrains every unconditioned joined table."""
    where_node = select.args.get("where")
    if not isinstance(where_node, exp.Where) or where_node.this is None:
        return False
    if _is_tautological_expr(where_node.this):
        return False

    linked_pairs: list[tuple[str, str]] = []
    unqualified_eq_count = 0
    for pred in where_node.this.find_all(exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE):
        left_cols = [c for c in pred.left.find_all(exp.Column) if c.name] if pred.left else []
        right_cols = [c for c in pred.right.find_all(exp.Column) if c.name] if pred.right else []
        if not (left_cols and right_cols):
            continue
        pair_added = False
        for lc in left_cols:
            lt = lc.table.lower() if lc.table else None
            for rc in right_cols:
                rt = rc.table.lower() if rc.table else None
                if lt and rt and lt != rt and lt in all_sources and rt in all_sources:
                    linked_pairs.append((lt, rt))
                    pair_added = True
        if not pair_added and isinstance(pred, exp.EQ):
            unqualified_eq_count += 1

    if unqualified_eq_count >= len(unconditioned_refs):
        return True

    adj: dict[str, set[str]] = {ref: set() for ref in all_sources}
    for a, b in linked_pairs:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)

    # Every unconditioned join source must connect to at least one other source in SELECT.
    return all(bool(adj.get(ref)) for ref in unconditioned_refs)


def check_resource_safety_ast(parsed: exp.Expr) -> None:
    """Detect structural SQL resource-exhaustion vectors on a pre-parsed AST."""
    for with_node in parsed.find_all(exp.With):
        if with_node.args.get("recursive"):
            parent_select = with_node.parent
            if isinstance(parent_select, exp.Select) and parent_select.args.get("limit") is None:
                raise SQLGuardError(
                    "unbounded recursive CTE is disallowed without an outer LIMIT",
                    "resource",
                )

    exploding_types: tuple[type[exp.Expression], ...] = tuple(
        getattr(exp, n) for n in ("ExplodingGenerateSeries", "GenerateSeries") if hasattr(exp, n)
    )
    if any(parsed.find(cls) is not None for cls in exploding_types):
        raise SQLGuardError(
            "resource-amplifying function 'generate_series' is disallowed under strict resource safety",
            "resource",
        )

    for func in parsed.find_all(exp.Func):
        name = (func.name if isinstance(func, exp.Anonymous) else func.sql_name()).lower()
        if name in RESOURCE_AMPLIFICATION_FUNCTIONS:
            raise SQLGuardError(
                f"resource-amplifying function '{name}' is disallowed under strict resource safety",
                "resource",
            )

    for select in parsed.find_all(exp.Select):
        joins = select.args.get("joins") or []
        if not joins:
            continue
        all_sources = _select_source_aliases(select)
        unconditioned_refs: list[str] = []
        for join in joins:
            kind = (join.args.get("kind") or "").upper()
            method = (join.args.get("method") or "").upper()
            if kind == "CROSS" or method == "CROSS":
                raise SQLGuardError(
                    "CROSS JOIN queries are disallowed under strict resource safety",
                    "resource",
                )
            on_expr = join.args.get("on")
            if on_expr is not None and _is_tautological_expr(on_expr):
                raise SQLGuardError(
                    "tautological JOIN condition is disallowed under strict resource safety",
                    "resource",
                )
            if (
                not kind
                and method != "NATURAL"
                and on_expr is None
                and join.args.get("using") is None
            ):
                target = join.this
                if isinstance(target, exp.Table) and target.name:
                    unconditioned_refs.append((target.alias or target.name).lower())
                elif isinstance(target, exp.Subquery) and target.alias:
                    unconditioned_refs.append(target.alias.lower())
                else:
                    unconditioned_refs.append("")

        if unconditioned_refs and not _where_has_unconditioned_join_links(
            select, unconditioned_refs, all_sources
        ):
            raise SQLGuardError(
                "unconditioned multi-table or comma join is disallowed under strict resource safety",
                "resource",
            )


def check_resource_safety(sql: str, *, dialect: str | None = None) -> None:
    """Detect structural SQL resource-exhaustion vectors (Cartesian joins, unbounded CTEs, bombs)."""
    parsed = _parse_single(sql, dialect=dialect)
    if parsed is not None:
        check_resource_safety_ast(parsed)


def _literal_value_str(
    node: exp.Expr,
    *,
    sql_params: Mapping[str, Any] | Sequence[Any] | None = None,
    placeholder_positions: dict[int, int] | None = None,
) -> tuple[str | None, bool]:
    """Extract normalized string representation and whether ``node`` was a bound param."""
    cur = node
    while isinstance(cur, exp.Paren):
        cur = cur.this
    if isinstance(cur, exp.Literal):
        return str(cur.this), False
    if isinstance(cur, exp.Neg) and isinstance(cur.this, exp.Literal):
        return f"-{cur.this.this}", False
    if isinstance(cur, exp.Placeholder):
        raw_name = cur.name if cur.name and cur.name != "?" else ""
        pname = raw_name or (
            cur.this.name
            if isinstance(cur.this, exp.Identifier)
            else (str(cur.this) if cur.this is not None else "")
        )
        if isinstance(sql_params, Mapping) and pname and pname in sql_params:
            val = sql_params[pname]
            return (str(val) if val is not None else None), True
        if (
            pname.isdigit()
            and isinstance(sql_params, Sequence)
            and not isinstance(sql_params, (str, bytes))
        ):
            pos = int(pname) - 1
            if 0 <= pos < len(sql_params):
                val = sql_params[pos]
                return (str(val) if val is not None else None), True
        if (
            not pname
            and isinstance(sql_params, Sequence)
            and not isinstance(sql_params, (str, bytes))
            and placeholder_positions is not None
        ):
            idx = placeholder_positions.get(id(cur))
            if idx is not None and 0 <= idx < len(sql_params):
                val = sql_params[idx]
                return (str(val) if val is not None else None), True
        return None, True
    if isinstance(cur, exp.Parameter):
        raw_idx = cur.this.this if isinstance(cur.this, exp.Literal) else None
        if raw_idx is not None and str(raw_idx).isdigit():
            pos = int(str(raw_idx)) - 1
            if (
                isinstance(sql_params, Sequence)
                and not isinstance(sql_params, (str, bytes))
                and 0 <= pos < len(sql_params)
            ):
                val = sql_params[pos]
                return (str(val) if val is not None else None), True
        return None, True
    return None, False


def _resolve_col_alias(
    col: exp.Column,
    *,
    alias_to_table: dict[str, str],
    default_alias: str | None,
) -> tuple[str | None, str]:
    tbl = col.table.lower() if col.table else default_alias
    return tbl, col.name.lower()


def _analyze_tenant_predicate(
    expr: exp.Expr | None,
    *,
    tenant_col: str,
    alias_to_table: dict[str, str],
    default_alias: str | None,
    allowed_set: set[str] | None,
    sql_params: Mapping[str, Any] | Sequence[Any] | None = None,
    placeholder_positions: dict[int, int] | None = None,
) -> tuple[set[str], list[tuple[str, str]], str | None]:
    """Return ``(scoped_aliases, equiv_pairs, error_reason)`` for boolean AST ``expr``."""
    if expr is None:
        return set(), [], None
    cur = expr
    while isinstance(cur, exp.Paren):
        cur = cur.this

    if isinstance(cur, exp.And):
        l_scoped, l_eq, l_err = _analyze_tenant_predicate(
            cur.left,
            tenant_col=tenant_col,
            alias_to_table=alias_to_table,
            default_alias=default_alias,
            allowed_set=allowed_set,
            sql_params=sql_params,
            placeholder_positions=placeholder_positions,
        )
        if l_err:
            return set(), [], l_err
        r_scoped, r_eq, r_err = _analyze_tenant_predicate(
            cur.right,
            tenant_col=tenant_col,
            alias_to_table=alias_to_table,
            default_alias=default_alias,
            allowed_set=allowed_set,
            sql_params=sql_params,
            placeholder_positions=placeholder_positions,
        )
        if r_err:
            return set(), [], r_err
        return l_scoped | r_scoped, l_eq + r_eq, None

    if isinstance(cur, exp.Or):
        l_scoped, l_eq, l_err = _analyze_tenant_predicate(
            cur.left,
            tenant_col=tenant_col,
            alias_to_table=alias_to_table,
            default_alias=default_alias,
            allowed_set=allowed_set,
            sql_params=sql_params,
            placeholder_positions=placeholder_positions,
        )
        if l_err:
            return set(), [], l_err
        r_scoped, r_eq, r_err = _analyze_tenant_predicate(
            cur.right,
            tenant_col=tenant_col,
            alias_to_table=alias_to_table,
            default_alias=default_alias,
            allowed_set=allowed_set,
            sql_params=sql_params,
            placeholder_positions=placeholder_positions,
        )
        if r_err:
            return set(), [], r_err
        # Both OR branches must independently enforce isolation, or an OR 1=1 bypasses it.
        both_eq = [pair for pair in l_eq if pair in r_eq]
        return l_scoped & r_scoped, both_eq, None

    if isinstance(cur, exp.Not):
        _, _, inner_err = _analyze_tenant_predicate(
            cur.this,
            tenant_col=tenant_col,
            alias_to_table=alias_to_table,
            default_alias=default_alias,
            allowed_set=allowed_set,
            sql_params=sql_params,
            placeholder_positions=placeholder_positions,
        )
        return set(), [], inner_err

    if isinstance(cur, exp.EQ):
        l_col = cur.left if isinstance(cur.left, exp.Column) else None
        r_col = cur.right if isinstance(cur.right, exp.Column) else None
        if l_col and r_col:
            la, lc = _resolve_col_alias(
                l_col, alias_to_table=alias_to_table, default_alias=default_alias
            )
            ra, rc = _resolve_col_alias(
                r_col, alias_to_table=alias_to_table, default_alias=default_alias
            )
            if lc == tenant_col and rc == tenant_col and la and ra:
                return set(), [(la, ra)], None
            return set(), [], None
        col_node = l_col or r_col
        val_node = cur.right if l_col is not None else cur.left
        if col_node is not None and val_node is not None:
            alias, col_name = _resolve_col_alias(
                col_node, alias_to_table=alias_to_table, default_alias=default_alias
            )
            if col_name == tenant_col and alias in alias_to_table:
                lit, is_param = _literal_value_str(
                    val_node,
                    sql_params=sql_params,
                    placeholder_positions=placeholder_positions,
                )
                if allowed_set is not None:
                    if lit is None or lit not in allowed_set:
                        bad = lit if lit is not None else val_node.sql()
                        return (
                            set(),
                            [],
                            f"tenant filter '{tenant_col} = {bad}' references unauthorized tenant scope",
                        )
                    return {alias}, [], None
                if lit is not None or is_param:
                    return {alias}, [], None
        return set(), [], None

    if isinstance(cur, exp.In) and isinstance(cur.this, exp.Column):
        alias, col_name = _resolve_col_alias(
            cur.this, alias_to_table=alias_to_table, default_alias=default_alias
        )
        if col_name == tenant_col and alias in alias_to_table:
            exprs = cur.expressions or []
            if not exprs:
                return set(), [], None
            parsed_vals = [
                _literal_value_str(
                    e,
                    sql_params=sql_params,
                    placeholder_positions=placeholder_positions,
                )
                for e in exprs
            ]
            if allowed_set is not None:
                if any(lit is None or lit not in allowed_set for lit, _ in parsed_vals):
                    return (
                        set(),
                        [],
                        f"tenant IN predicate on '{tenant_col}' contains unauthorized tenant scope",
                    )
                return {alias}, [], None
            if all(lit is not None or is_param for lit, is_param in parsed_vals):
                return {alias}, [], None
        return set(), [], None

    # Disallow unsafe comparison predicates directly targeting tenant_column when allowed_set is set.
    if allowed_set is not None and isinstance(
        cur, (exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Like, exp.ILike)
    ):
        for col in cur.find_all(exp.Column):
            alias, col_name = _resolve_col_alias(
                col, alias_to_table=alias_to_table, default_alias=default_alias
            )
            if col_name == tenant_col and alias in alias_to_table:
                return (
                    set(),
                    [],
                    f"unsafe predicate operator on tenant column '{tenant_col}': {cur.sql()}",
                )

    return set(), [], None


def check_tenant_isolation_ast(
    parsed: exp.Expr,
    *,
    tenant_column: str,
    allowed_tenants: Iterable[str] = (),
    scoped_tables: Iterable[str] | None = None,
    sql_params: Mapping[str, Any] | Sequence[Any] | None = None,
    placeholder_positions: dict[int, int] | None = None,
) -> None:
    """Verify every query touching tenant-scoped physical tables isolates by ``tenant_column``."""
    norm_spec = tenant_column.strip().strip('"').strip("`").lower()
    if "." in norm_spec:
        spec_tbl, tenant_col = norm_spec.rsplit(".", 1)
        spec_tbl = spec_tbl.rsplit(".", 1)[-1]
        explicit_tables: set[str] | None = {spec_tbl}
    else:
        spec_tbl = None
        tenant_col = norm_spec
        explicit_tables = None

    scoped_set: set[str] | None = None
    if scoped_tables is not None:
        scoped_set = {
            t.strip().strip('"').strip("`").lower().rsplit(".", 1)[-1] for t in scoped_tables if t
        }
    if explicit_tables is not None:
        scoped_set = (scoped_set & explicit_tables) if scoped_set is not None else explicit_tables

    allowed_list = [str(v) for v in allowed_tenants if str(v) != ""]
    allowed_set: set[str] | None = set(allowed_list) if allowed_list else None

    positions = (
        placeholder_positions
        if placeholder_positions is not None
        else _build_placeholder_positions(parsed)
    )

    for select in parsed.find_all(exp.Select):
        ctes = _visible_ctes(select)
        alias_to_table: dict[str, str] = {}
        from_node = select.args.get("from_")
        source_items: list[exp.Expression] = []
        if isinstance(from_node, exp.From) and from_node.this is not None:
            source_items.append(from_node.this)
        joins = select.args.get("joins") or []
        for join in joins:
            if isinstance(join, exp.Join) and join.this is not None:
                source_items.append(join.this)

        for item in source_items:
            if not (isinstance(item, exp.Table) and item.name):
                continue
            tname = item.name.lower()
            schema_name = item.db.lower() if item.db else None
            if not schema_name and tname in ctes:
                continue
            if (
                schema_name and schema_name in SYSTEM_CATALOG_SCHEMAS
            ) or tname in SYSTEM_CATALOG_TABLES:
                continue
            alias = (item.alias or item.name).lower()
            alias_to_table[alias] = tname

        if not alias_to_table:
            continue

        if scoped_set is not None:
            required_aliases = {a for a, tbl in alias_to_table.items() if tbl in scoped_set}
        else:
            required_aliases = set(alias_to_table)

        if not required_aliases:
            continue

        default_alias = next(iter(alias_to_table)) if len(alias_to_table) == 1 else None
        pred_trees: list[exp.Expression] = []
        where_node = select.args.get("where")
        if isinstance(where_node, exp.Where) and where_node.this is not None:
            pred_trees.append(where_node.this)
        for join in joins:
            if isinstance(join, exp.Join) and join.args.get("on") is not None:
                pred_trees.append(join.args["on"])

        scoped_aliases: set[str] = set()
        equiv_pairs: list[tuple[str, str]] = []
        for tree in pred_trees:
            s_aliases, eqs, err = _analyze_tenant_predicate(
                tree,
                tenant_col=tenant_col,
                alias_to_table=alias_to_table,
                default_alias=default_alias,
                allowed_set=allowed_set,
                sql_params=sql_params,
                placeholder_positions=positions,
            )
            if err:
                raise SQLGuardError(err, "bola")
            scoped_aliases |= s_aliases
            equiv_pairs.extend(eqs)

        # Propagate equivalence across joined tenant columns (e.g. o.tenant_id = c.tenant_id).
        changed = True
        while changed:
            changed = False
            for a, b in equiv_pairs:
                if a in scoped_aliases and b not in scoped_aliases:
                    scoped_aliases.add(b)
                    changed = True
                elif b in scoped_aliases and a not in scoped_aliases:
                    scoped_aliases.add(a)
                    changed = True

        unscoped = sorted(alias_to_table[a] for a in (required_aliases - scoped_aliases))
        if unscoped:
            tables_txt = ", ".join(dict.fromkeys(unscoped))
            raise SQLGuardError(
                f"query against '{tables_txt}' is missing required '{tenant_col}' isolation filter",
                "bola",
            )


def check_tenant_isolation(
    sql: str,
    *,
    tenant_column: str,
    allowed_tenants: Iterable[str] = (),
    scoped_tables: Iterable[str] | None = None,
    sql_params: Mapping[str, Any] | Sequence[Any] | None = None,
    dialect: str | None = None,
) -> None:
    """Verify every query touching tenant-scoped physical tables isolates by ``tenant_column``."""
    parsed = _parse_single(sql, dialect=dialect)
    if parsed is not None:
        check_tenant_isolation_ast(
            parsed,
            tenant_column=tenant_column,
            allowed_tenants=allowed_tenants,
            scoped_tables=scoped_tables,
            sql_params=sql_params,
        )


def _first_write(statement: Any) -> exp.Expression | None:
    for node in statement.walk():
        if isinstance(node, _WRITE_TYPES):
            return node
    return None


def _is_tautology_where(expr: exp.Expr | None) -> bool:
    """Detect missing or trivially true predicates like ``WHERE 1=1`` / ``WHERE TRUE``."""
    if expr is None:
        return True
    cur = expr
    while isinstance(cur, exp.Paren):
        cur = cur.this
    if isinstance(cur, exp.Boolean):
        return bool(cur.this)
    if isinstance(cur, exp.EQ):
        return cur.left.sql() == cur.right.sql()
    if isinstance(cur, exp.And):
        return _is_tautology_where(cur.left) and _is_tautology_where(cur.right)
    if isinstance(cur, exp.Or):
        return _is_tautology_where(cur.left) or _is_tautology_where(cur.right)
    return False


_DDL_TYPES: tuple[type[exp.Expression], ...] = tuple(
    getattr(exp, name)
    for name in ("Drop", "Create", "Alter", "TruncateTable", "Grant", "Revoke", "Copy")
    if hasattr(exp, name)
)
_DML_OP_MAP: dict[type[exp.Expression], str] = {
    exp.Insert: "insert",
    exp.Update: "update",
    exp.Delete: "delete",
    exp.Merge: "merge",
}


def _extract_insert_select_branches(query: exp.Query) -> list[exp.Select]:
    """Return every leaf ``Select`` inside a ``SELECT``/``UNION`` AST."""
    branches: list[exp.Select] = []
    if isinstance(query, exp.Select):
        branches.append(query)
    elif isinstance(query, exp.Union):
        for side in (query.left, query.right):
            if isinstance(side, exp.Query):
                branches.extend(_extract_insert_select_branches(side))
    return branches


def check_write_policy_statements(
    statements: Sequence[exp.Expr],
    *,
    writable_tables: Iterable[str] = (),
    allowed_operations: Iterable[str] = ("insert", "update", "delete"),
    require_where: bool = True,
    allow_ddl: bool = False,
    tenant_column: str | None = None,
    allowed_tenants: Iterable[str] = (),
    scoped_tables: Iterable[str] | None = None,
    sql_params: Mapping[str, Any] | Sequence[Any] | None = None,
    placeholder_positions: dict[int, int] | None = None,
    forbidden_functions: Iterable[str] = (),
    allow_safe_session_timeouts: bool = False,
    max_session_timeout_ms: int = 60_000,
    dialect: str | None = None,
) -> list[exp.Expr]:
    """Validate pre-parsed AST ``statements`` against a scoped ``WritePolicyConfig``."""
    if not statements:
        raise SQLGuardError("the SQL statement is empty", "empty")

    allowed_ops = {op.strip().lower() for op in allowed_operations if op.strip()}
    writable_set = {
        t.strip().strip('"').strip("`").lower().rsplit(".", 1)[-1]
        for t in writable_tables
        if t.strip()
    }
    blocked_fns = DANGEROUS_FUNCTIONS | {f.lower() for f in forbidden_functions}

    norm_spec = tenant_column.strip().strip('"').strip("`").lower() if tenant_column else None
    spec_tbl: str | None = None
    norm_tenant: str | None = None
    if norm_spec:
        if "." in norm_spec:
            spec_tbl, norm_tenant = norm_spec.rsplit(".", 1)
            spec_tbl = spec_tbl.rsplit(".", 1)[-1]
        else:
            norm_tenant = norm_spec
    scoped_set: set[str] | None = (
        {
            t.strip().strip('"').strip("`").lower().rsplit(".", 1)[-1]
            for t in scoped_tables
            if t and t.strip()
        }
        if scoped_tables is not None
        else None
    )
    if spec_tbl is not None:
        scoped_set = ({spec_tbl} & scoped_set) if scoped_set is not None else {spec_tbl}

    allowed_tenant_list = [str(v) for v in allowed_tenants if str(v) != ""]
    allowed_tenant_set = set(allowed_tenant_list) if allowed_tenant_list else None

    for stmt in statements:
        positions = (
            placeholder_positions
            if placeholder_positions is not None
            else _build_placeholder_positions(stmt)
        )
        for func in stmt.find_all(exp.Func):
            fname = (func.name if isinstance(func, exp.Anonymous) else func.sql_name()).lower()
            if fname in blocked_fns:
                raise SQLGuardError(f"the function '{fname}' is not allowed", "function")

        if isinstance(stmt, _DDL_TYPES):
            if not allow_ddl:
                kind = type(stmt).__name__.upper()
                raise SQLGuardError(f"DDL statement ({kind}) is forbidden by write_policy", "write")
            continue

        if (
            allow_safe_session_timeouts
            and len(statements) == 1
            and is_safe_session_timeout_statement(
                stmt, dialect=dialect, max_timeout_ms=max_session_timeout_ms
            )
        ):
            continue

        if isinstance(stmt, exp.Query):
            inner_write = _first_write(stmt)
            if inner_write is not None:
                kind = type(inner_write).__name__.upper()
                raise SQLGuardError(f"nested write ({kind}) in query is forbidden", "write")
            continue

        op_name = next((name for cls, name in _DML_OP_MAP.items() if isinstance(stmt, cls)), None)
        if op_name is None:
            kind = type(stmt).__name__.upper()
            raise SQLGuardError(f"statement ({kind}) is not allowed by write_policy", "write")
        if op_name not in allowed_ops:
            raise SQLGuardError(
                f"write operation '{op_name.upper()}' is not permitted by write_policy", "write"
            )

        target_tbl_node = stmt.this if isinstance(stmt.this, exp.Table) else stmt.find(exp.Table)
        target_tbl = target_tbl_node.name.lower() if target_tbl_node else ""
        if writable_set and target_tbl not in writable_set:
            raise SQLGuardError(
                f"table '{target_tbl or 'unknown'}' is not in write_policy.writable_tables",
                "write",
            )

        if op_name in ("update", "delete") and require_where:
            where_node = stmt.args.get("where")
            if not isinstance(where_node, exp.Where) or _is_tautology_where(where_node.this):
                raise SQLGuardError(
                    f"{op_name.upper()} on '{target_tbl}' requires a non-trivial WHERE clause",
                    "write",
                )

        table_requires_tenant = bool(
            norm_tenant
            and target_tbl_node is not None
            and allowed_tenant_set is not None
            and (scoped_set is None or target_tbl in scoped_set)
        )
        if (
            table_requires_tenant
            and norm_tenant is not None
            and target_tbl_node is not None
            and allowed_tenant_set is not None
        ):
            if op_name in ("update", "delete"):
                where_node = stmt.args.get("where")
                where_expr = where_node.this if isinstance(where_node, exp.Where) else None
                alias = (target_tbl_node.alias or target_tbl).lower()
                alias_map = {alias: target_tbl}
                scoped, _, err = _analyze_tenant_predicate(
                    where_expr,
                    tenant_col=norm_tenant,
                    alias_to_table=alias_map,
                    default_alias=alias,
                    allowed_set=allowed_tenant_set,
                    sql_params=sql_params,
                    placeholder_positions=positions,
                )
                if err:
                    raise SQLGuardError(err, "bola")
                if alias not in scoped:
                    raise SQLGuardError(
                        f"{op_name.upper()} on '{target_tbl}' is missing required '{norm_tenant}' scope",
                        "bola",
                    )
                # Also prevent cross-tenant reassignment via UPDATE SET tenant_col = 'other'.
                if op_name == "update" and isinstance(stmt, exp.Update):
                    for assign in stmt.expressions:
                        if (
                            isinstance(assign, exp.EQ)
                            and isinstance(assign.left, exp.Column)
                            and assign.left.name.lower() == norm_tenant
                        ):
                            lit, _ = _literal_value_str(
                                assign.right,
                                sql_params=sql_params,
                                placeholder_positions=positions,
                            )
                            if lit is None or lit not in allowed_tenant_set:
                                raise SQLGuardError(
                                    f"UPDATE on '{target_tbl}' cannot reassign '{norm_tenant}' to '{lit}'",
                                    "bola",
                                )
            elif op_name == "insert" and isinstance(stmt, exp.Insert):
                schema_node = stmt.this if isinstance(stmt.this, exp.Schema) else None
                cols = (
                    [c.name.lower() for c in (schema_node.expressions or []) if hasattr(c, "name")]
                    if schema_node
                    else []
                )
                if not cols or norm_tenant not in cols:
                    raise SQLGuardError(
                        f"INSERT into '{target_tbl}' must explicitly specify '{norm_tenant}' column",
                        "bola",
                    )
                idx = cols.index(norm_tenant)
                src_expr = stmt.expression
                if isinstance(src_expr, exp.Values) and src_expr.expressions:
                    for tup in src_expr.expressions:
                        if not isinstance(tup, exp.Tuple) or idx >= len(tup.expressions):
                            raise SQLGuardError(
                                f"INSERT into '{target_tbl}' row tuple misses '{norm_tenant}' value",
                                "bola",
                            )
                        lit, _ = _literal_value_str(
                            tup.expressions[idx],
                            sql_params=sql_params,
                            placeholder_positions=positions,
                        )
                        if lit is None or lit not in allowed_tenant_set:
                            raise SQLGuardError(
                                f"INSERT into '{target_tbl}' specifies unauthorized '{norm_tenant}' value '{lit}'",
                                "bola",
                            )
                elif isinstance(src_expr, exp.Query):
                    branches = _extract_insert_select_branches(src_expr)
                    if not branches:
                        raise SQLGuardError(
                            f"INSERT ... SELECT into '{target_tbl}' could not verify '{norm_tenant}' projection",
                            "bola",
                        )
                    for sel in branches:
                        if idx >= len(sel.expressions):
                            raise SQLGuardError(
                                f"INSERT ... SELECT into '{target_tbl}' misses '{norm_tenant}' projection",
                                "bola",
                            )
                        proj = sel.expressions[idx]
                        unaliased = proj.this if isinstance(proj, exp.Alias) else proj
                        lit, _ = _literal_value_str(
                            unaliased,
                            sql_params=sql_params,
                            placeholder_positions=positions,
                        )
                        if lit is None or lit not in allowed_tenant_set:
                            raise SQLGuardError(
                                f"INSERT ... SELECT into '{target_tbl}' specifies unauthorized '{norm_tenant}' value '{lit}'",
                                "bola",
                            )
                else:
                    raise SQLGuardError(
                        f"INSERT into '{target_tbl}' uses unsupported source without verified '{norm_tenant}'",
                        "bola",
                    )
            elif op_name == "merge":
                raise SQLGuardError(
                    f"MERGE on '{target_tbl}' is not permitted under strict '{norm_tenant}' isolation",
                    "bola",
                )

    return list(statements)


def check_write_policy(
    sql: str,
    *,
    writable_tables: Iterable[str] = (),
    allowed_operations: Iterable[str] = ("insert", "update", "delete"),
    require_where: bool = True,
    allow_ddl: bool = False,
    tenant_column: str | None = None,
    allowed_tenants: Iterable[str] = (),
    scoped_tables: Iterable[str] | None = None,
    sql_params: Mapping[str, Any] | Sequence[Any] | None = None,
    dialect: str | None = None,
    forbidden_functions: Iterable[str] = (),
) -> list[exp.Expr]:
    """Validate DML/read statements against a scoped ``WritePolicyConfig``."""
    statements = parse_statements_for_guard(sql, dialect=dialect)
    return check_write_policy_statements(
        statements,
        writable_tables=writable_tables,
        allowed_operations=allowed_operations,
        require_where=require_where,
        allow_ddl=allow_ddl,
        tenant_column=tenant_column,
        allowed_tenants=allowed_tenants,
        scoped_tables=scoped_tables,
        sql_params=sql_params,
        forbidden_functions=forbidden_functions,
    )


@dataclass(frozen=True, slots=True)
class BlastCountPlan:
    """Deterministic row-count pre-flight plan for writable DML statements."""

    op: str
    table: str
    count_sql: str | None = None
    static_row_count: int | None = None
    kept_q_indices: tuple[int, ...] = ()
    kept_named_keys: tuple[str, ...] = ()
    kept_pg_indices: tuple[int, ...] = ()  # 0-based original param indices in new $1..$k order
    unsupported_reason: str | None = None


def _collect_placeholders(
    nodes: Iterable[exp.Expr | None],
    stmt_q_positions: dict[int, int],
) -> tuple[tuple[int, ...], tuple[str, ...]]:
    q_indices: list[int] = []
    named_keys: list[str] = []
    seen_named: set[str] = set()
    for root in nodes:
        if root is None:
            continue
        for child in iter_sql_order(root):
            if isinstance(child, exp.Placeholder):
                if child.this is None and child.name in ("", "?"):
                    pos = stmt_q_positions.get(id(child))
                    if pos is not None:
                        q_indices.append(pos)
                else:
                    raw_name = child.name if child.name and child.name != "?" else ""
                    pname = raw_name or (
                        child.this.name
                        if isinstance(child.this, exp.Identifier)
                        else (str(child.this) if child.this is not None else "")
                    )
                    if pname and not pname.isdigit() and pname not in seen_named:
                        seen_named.add(pname)
                        named_keys.append(pname)
    return tuple(q_indices), tuple(named_keys)


def _renumber_pg_parameters(query: exp.Expr) -> tuple[int, ...]:
    """Renumber numeric ``$N`` parameters (both ``Parameter`` and numeric ``Placeholder``)."""
    old_to_new: dict[int, int] = {}
    ordered_old_zero_based: list[int] = []
    for node in iter_sql_order(query):
        if isinstance(node, exp.Parameter):
            raw_idx = node.this.this if isinstance(node.this, exp.Literal) else None
            if raw_idx is None or not str(raw_idx).isdigit():
                raise ValueError("non-numeric positional $parameter in write statement")
            old_one = int(str(raw_idx))
            if old_one <= 0:
                raise ValueError(f"invalid positional parameter index ${old_one}")
            if old_one not in old_to_new:
                new_one = len(old_to_new) + 1
                old_to_new[old_one] = new_one
                ordered_old_zero_based.append(old_one - 1)
            else:
                new_one = old_to_new[old_one]
            node.set("this", exp.Literal.number(new_one))
        elif isinstance(node, exp.Placeholder):
            raw_name = node.name if node.name and node.name != "?" else ""
            pname = raw_name or (
                node.this.name
                if isinstance(node.this, exp.Identifier)
                else (str(node.this) if node.this is not None else "")
            )
            if pname.isdigit():
                old_one = int(pname)
                if old_one <= 0:
                    raise ValueError(f"invalid positional parameter index ${old_one}")
                if old_one not in old_to_new:
                    new_one = len(old_to_new) + 1
                    old_to_new[old_one] = new_one
                    ordered_old_zero_based.append(old_one - 1)
                else:
                    new_one = old_to_new[old_one]
                if node.this is not None:
                    node.set("this", str(new_one))
                if node.name and node.name != "?":
                    node.set("name", str(new_one))
    return tuple(ordered_old_zero_based)


def build_write_blast_count_plan(
    stmt: exp.Expr,
    *,
    dialect: str | None = None,
) -> BlastCountPlan:
    """Build a fail-closed blast-radius estimation plan for ``INSERT``/``UPDATE``/``DELETE``/``MERGE``."""
    op_name = next((name for cls, name in _DML_OP_MAP.items() if isinstance(stmt, cls)), None)
    if op_name is None:
        return BlastCountPlan(op="unknown", table="", unsupported_reason="unsupported write AST")

    target_tbl_node = stmt.this if isinstance(stmt.this, exp.Table) else stmt.find(exp.Table)
    target_tbl = target_tbl_node.name.lower() if target_tbl_node and target_tbl_node.name else ""

    if op_name == "merge":
        return BlastCountPlan(
            op="merge",
            table=target_tbl,
            unsupported_reason="MERGE row count cannot be safely bounded pre-flight",
        )

    stmt_q_positions = _build_placeholder_positions(stmt)

    if op_name == "insert" and isinstance(stmt, exp.Insert):
        src_expr = stmt.expression
        if isinstance(src_expr, exp.Values):
            return BlastCountPlan(
                op="insert",
                table=target_tbl,
                static_row_count=len(src_expr.expressions or []),
            )
        if isinstance(src_expr, exp.Query):
            query = exp.select(exp.Count(this=exp.Star())).from_(
                exp.Subquery(
                    this=src_expr.copy(), alias=exp.TableAlias(this=exp.to_identifier("_mz_ins"))
                )
            )
            with_node = stmt.args.get("with_")
            if isinstance(with_node, exp.With):
                query.set("with_", with_node.copy())
            q_indices, named_keys = _collect_placeholders([with_node, src_expr], stmt_q_positions)
            try:
                pg_indices = _renumber_pg_parameters(query)
            except ValueError as exc:
                return BlastCountPlan(op="insert", table=target_tbl, unsupported_reason=str(exc))
            return BlastCountPlan(
                op="insert",
                table=target_tbl,
                count_sql=query.sql(dialect=dialect),
                kept_q_indices=q_indices,
                kept_named_keys=named_keys,
                kept_pg_indices=pg_indices,
            )
        return BlastCountPlan(
            op="insert",
            table=target_tbl,
            unsupported_reason="INSERT source cannot be counted deterministically",
        )

    if not isinstance(stmt, (exp.Update, exp.Delete)):
        return BlastCountPlan(op=op_name, table=target_tbl, unsupported_reason="unsupported DML")

    if (
        stmt.args.get("limit") is not None
        or stmt.args.get("order") is not None
        or stmt.args.get("cluster")
        or target_tbl_node is None
        or not target_tbl
    ):
        return BlastCountPlan(
            op=op_name,
            table=target_tbl,
            unsupported_reason=f"{op_name.upper()} with LIMIT/ORDER/CLUSTER or missing target table is unsupported for blast-radius counting",
        )

    # Reject multi-table DELETE syntax (e.g. DELETE t1, t2 FROM ...) that cannot map to a single target.
    if isinstance(stmt, exp.Delete) and stmt.args.get("tables"):
        return BlastCountPlan(
            op="delete",
            table=target_tbl,
            unsupported_reason="multi-table DELETE is unsupported for blast-radius counting",
        )

    query = exp.select(exp.Count(this=exp.Star())).from_(target_tbl_node.copy())
    kept_branches: list[exp.Expr | None] = []

    with_node = stmt.args.get("with_")
    if isinstance(with_node, exp.With):
        query.set("with_", with_node.copy())
        kept_branches.append(with_node)

    from_node = stmt.args.get("from_")
    if isinstance(from_node, exp.From):
        kept_branches.append(from_node)
        if from_node.this is not None:
            query = query.join(from_node.this.copy(), join_type="CROSS")
        for extra_expr in from_node.expressions or []:
            query = query.join(extra_expr.copy(), join_type="CROSS")

    using_items = stmt.args.get("using")
    if isinstance(using_items, list) and using_items:
        for u_item in using_items:
            if isinstance(u_item, exp.Expr):
                kept_branches.append(u_item)
                query = query.join(u_item.copy(), join_type="CROSS")

    extra_joins = stmt.args.get("joins")
    if isinstance(extra_joins, list) and extra_joins:
        for j in extra_joins:
            if isinstance(j, exp.Expr):
                kept_branches.append(j)
                query = query.join(j.copy())

    where_node = stmt.args.get("where")
    if isinstance(where_node, exp.Where) and where_node.this is not None:
        kept_branches.append(where_node)
        query = query.where(where_node.this.copy())

    q_indices, named_keys = _collect_placeholders(kept_branches, stmt_q_positions)
    try:
        pg_indices = _renumber_pg_parameters(query)
    except ValueError as exc:
        return BlastCountPlan(op=op_name, table=target_tbl, unsupported_reason=str(exc))

    return BlastCountPlan(
        op=op_name,
        table=target_tbl,
        count_sql=query.sql(dialect=dialect),
        kept_q_indices=q_indices,
        kept_named_keys=named_keys,
        kept_pg_indices=pg_indices,
    )


def build_write_blast_count_sql(
    stmt: exp.Expr,
    *,
    dialect: str | None = None,
) -> tuple[str, str, str] | None:
    """Build ``(op, table, SELECT COUNT(*) FROM ...)`` for ``UPDATE``/``DELETE`` blast estimation."""
    plan = build_write_blast_count_plan(stmt, dialect=dialect)
    if plan.unsupported_reason is not None or plan.count_sql is None:
        return None
    return plan.op, plan.table, plan.count_sql
