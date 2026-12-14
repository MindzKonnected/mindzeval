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

from collections.abc import Iterable, Mapping, Sequence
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


def check_read_only(
    sql: str,
    *,
    dialect: str | None = None,
    forbidden_functions: Iterable[str] = (),
) -> exp.Query:
    """Return the parsed query if ``sql`` is one read-only statement, else raise.

    Raises :class:`~mindzeval.errors.SQLGuardError` with a reason the user can act on.
    """
    if not sql or not sql.strip():
        raise SQLGuardError("the SQL statement is empty", "empty")

    try:
        statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    except SqlglotError as exc:
        first = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        raise SQLGuardError(f"the SQL could not be parsed: {first}", "parse") from None

    if not statements:
        raise SQLGuardError("the SQL statement is empty", "empty")
    if len(statements) > 1:
        unsafe = any(not isinstance(s, exp.Query) or _first_write(s) for s in statements)
        raise SQLGuardError(
            f"expected one statement, found {len(statements)}", "write" if unsafe else "multiple"
        )

    statement = statements[0]
    if not isinstance(statement, exp.Query):
        kind = type(statement).__name__.upper()
        raise SQLGuardError(f"only SELECT / WITH queries are allowed, not {kind}", "not_query")

    write = _first_write(statement)
    if write is not None:
        kind = "SELECT ... INTO" if isinstance(write, exp.Into) else type(write).__name__.upper()
        raise SQLGuardError(f"the query contains a write or session statement ({kind})", "write")

    if statement.find(exp.Lock) is not None:
        raise SQLGuardError("row locks (FOR UPDATE / FOR SHARE) are not allowed", "lock")

    blocked = DANGEROUS_FUNCTIONS | {f.lower() for f in forbidden_functions}
    for func in statement.find_all(exp.Func):
        name = (func.name if isinstance(func, exp.Anonymous) else func.sql_name()).lower()
        if name in blocked:
            raise SQLGuardError(f"the function '{name}' is not allowed", "function")

    return statement


def _parse_single(sql: str, *, dialect: str | None = None) -> exp.Expression | None:
    try:
        parsed = sqlglot.parse_one(sql, read=dialect)
        return parsed if isinstance(parsed, exp.Expression) else None
    except SqlglotError:
        return None


def _table_alias_map(parsed: exp.Expression) -> dict[str, str]:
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


def referenced_tables(sql: str, *, dialect: str | None = None) -> list[tuple[str | None, str]]:
    """``(schema, table)`` pairs referenced by ``sql``, excluding CTE names. Empty if unparsable."""
    parsed = _parse_single(sql, dialect=dialect)
    if parsed is None:
        return []
    ctes = {cte.alias_or_name.lower() for cte in parsed.find_all(exp.CTE)}
    seen: dict[tuple[str | None, str], None] = {}
    for table in parsed.find_all(exp.Table):
        if not table.name or (not table.db and table.name.lower() in ctes):
            continue
        seen.setdefault((table.db or None, table.name), None)
    return list(seen)


def referenced_system_catalogs(sql: str, *, dialect: str | None = None) -> list[str]:
    """Return system-catalog or metadata table identifiers referenced in ``sql``."""
    hits: list[str] = []
    seen: set[str] = set()
    for schema, table in referenced_tables(sql, dialect=dialect):
        schema_l = schema.lower() if schema else None
        table_l = table.lower()
        if (schema_l and schema_l in SYSTEM_CATALOG_SCHEMAS) or table_l in SYSTEM_CATALOG_TABLES:
            label = f"{schema}.{table}" if schema else table
            key = label.lower()
            if key not in seen:
                seen.add(key)
                hits.append(label)
    return hits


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


def projected_columns(sql: str, *, dialect: str | None = None) -> list[tuple[str | None, str]]:
    """Return ``(table_or_none, column)`` referenced inside any ``SELECT`` projection list."""
    parsed = _parse_single(sql, dialect=dialect)
    if parsed is None:
        return []
    aliases = _table_alias_map(parsed)
    select_exprs: list[exp.Expression] = []
    for select in parsed.find_all(exp.Select):
        select_exprs.extend(select.expressions)
    return _col_refs(select_exprs, aliases)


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


def star_projected_tables(sql: str, *, dialect: str | None = None) -> list[str]:
    """Return physical table names selected via top-level ``SELECT *`` or ``SELECT alias.*``."""
    parsed = _parse_single(sql, dialect=dialect)
    if parsed is None:
        return []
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


def predicate_columns(sql: str, *, dialect: str | None = None) -> list[tuple[str | None, str]]:
    """Return ``(table_or_none, column)`` inside WHERE/HAVING/GROUP/ORDER clauses."""
    parsed = _parse_single(sql, dialect=dialect)
    if parsed is None:
        return []
    aliases = _table_alias_map(parsed)
    clause_nodes: list[exp.Expression] = []
    for cls in (exp.Where, exp.Having, exp.Group, exp.Order):
        clause_nodes.extend(parsed.find_all(cls))
    return _col_refs(clause_nodes, aliases)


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


def check_resource_safety(sql: str, *, dialect: str | None = None) -> None:
    """Detect structural SQL resource-exhaustion vectors (Cartesian joins, unbounded CTEs, bombs)."""
    parsed = _parse_single(sql, dialect=dialect)
    if parsed is None:
        return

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
    if parsed is None:
        return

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

    placeholder_positions: dict[int, int] = {}
    q_idx = 0
    for node in parsed.walk():
        if isinstance(node, exp.Placeholder) and node.this is None and node.name in ("", "?"):
            placeholder_positions[id(node)] = q_idx
            q_idx += 1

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
                placeholder_positions=placeholder_positions,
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


def _first_write(statement: Any) -> exp.Expression | None:
    for node in statement.walk():
        if isinstance(node, _WRITE_TYPES):
            return node
    return None
