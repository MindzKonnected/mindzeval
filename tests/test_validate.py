from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from mindzeval import Case, Database
from mindzeval.schema.config import ValidationConfig
from mindzeval.validate import validate_cases


@pytest.fixture
def linked_db(tmp_path: Path) -> Path:
    path = tmp_path / "linked.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE customers (id INTEGER PRIMARY KEY, country TEXT);
        CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id), total REAL);
        CREATE VIEW v_orders AS SELECT * FROM orders;
        INSERT INTO customers VALUES (1, 'DE'), (2, 'FR'), (3, NULL);
        INSERT INTO orders VALUES (1, 1, 10), (2, 2, 20), (3, 99, 5);
        """
    )
    conn.commit()
    conn.close()
    return path


def _cases(*specs: dict) -> list[Case]:  # type: ignore[type-arg]
    return [Case.model_validate({"question": "q", **s}) for s in specs]


def _findings(
    path: Path, cases: list[Case], config: ValidationConfig | None = None
) -> dict[str, list[str]]:
    with Database(f"sqlite:///{path}") as db:
        report = validate_cases(cases, db, config or ValidationConfig())
    return {cid: [f.check for f in tv.findings] for (cid, _), tv in report.turns.items()}


def test_clean_reference_and_result_is_kept(linked_db: Path) -> None:
    cases = _cases(
        {"id": "ok", "reference_sql": "SELECT id FROM customers", "key": "id", "expected_rows": 3}
    )
    with Database(f"sqlite:///{linked_db}") as db:
        report = validate_cases(cases, db, ValidationConfig())
    check = report.get("ok", 0)
    assert (
        check is not None
        and not check.findings
        and check.result is not None
        and check.result.row_count == 3
    )


def test_errors_empty_and_drift(linked_db: Path) -> None:
    findings = _findings(
        linked_db,
        _cases(
            {"id": "broken", "reference_sql": "SELECT nope FROM customers"},
            {"id": "empty", "reference_sql": "SELECT id FROM customers WHERE id > 100"},
            {
                "id": "empty_ok",
                "reference_sql": "SELECT id FROM customers WHERE id > 100",
                "expect_empty": True,
            },
            {"id": "drift", "reference_sql": "SELECT id FROM customers", "expected_rows": 5},
            {
                "id": "scalar_drift",
                "reference_sql": "SELECT count(*) FROM customers",
                "compare": "scalar",
                "expected_rows": 4,
            },
        ),
    )
    assert findings["broken"] == ["reference_error"]
    assert findings["empty"] == ["empty"]
    assert findings["empty_ok"] == []
    assert findings["drift"] == ["drift"]
    assert findings["scalar_drift"] == ["drift"]


def test_empty_blocks_by_default_and_severity_is_configurable(linked_db: Path) -> None:
    cases = _cases({"id": "empty", "reference_sql": "SELECT id FROM customers WHERE id > 100"})
    with Database(f"sqlite:///{linked_db}") as db:
        assert validate_cases(cases, db, ValidationConfig()).get("empty", 0).blocked  # type: ignore[union-attr]
        relaxed = validate_cases(cases, db, ValidationConfig(empty="warn"))  # type: ignore[arg-type]
        assert not relaxed.get("empty", 0).blocked  # type: ignore[union-attr]
        off = validate_cases(cases, db, ValidationConfig(empty="off"))  # type: ignore[arg-type]
        assert off.get("empty", 0).findings == []  # type: ignore[union-attr]


def test_null_groups(linked_db: Path) -> None:
    findings = _findings(
        linked_db,
        _cases(
            {
                "id": "g",
                "reference_sql": "SELECT country, count(*) FROM customers GROUP BY country",
                "compare": "grouped",
            }
        ),
    )
    assert findings["g"] == ["null_groups"]


def test_orphans_detected_through_declared_foreign_key(linked_db: Path) -> None:
    findings = _findings(
        linked_db,
        _cases(
            {
                "id": "inflated",
                "reference_sql": "SELECT count(DISTINCT customer_id) FROM orders",
                "compare": "scalar",
            },
            {
                "id": "anchored",
                "reference_sql": "SELECT count(*) FROM customers c WHERE EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.id)",
                "compare": "scalar",
            },
            {
                "id": "unrelated",
                "reference_sql": "SELECT count(*) FROM orders",
                "compare": "scalar",
            },
        ),
    )
    assert findings["inflated"] == ["orphans"]
    assert findings["anchored"] == []
    assert findings["unrelated"] == []


def test_orphans_on_views_need_configured_relationships(linked_db: Path) -> None:
    cases = _cases(
        {
            "id": "view",
            "reference_sql": "SELECT count(DISTINCT customer_id) FROM v_orders",
            "compare": "scalar",
        }
    )
    assert _findings(linked_db, cases)["view"] == []
    config = ValidationConfig(relationships=["v_orders.customer_id -> customers.id"])
    assert _findings(linked_db, cases, config)["view"] == ["orphans"]


def test_static_expected_validation(linked_db: Path) -> None:
    cases = _cases({"id": "static_case", "expected_rows": 160, "key": "org_id"})
    with Database(f"sqlite:///{linked_db}") as db:
        report = validate_cases(cases, db, ValidationConfig())
    check = report.get("static_case", 0)
    assert check is not None
    assert check.result is not None
    assert check.result.row_count == 160
    assert len(check.findings) == 1
    assert check.findings[0].check == "static_expected"
    assert check.findings[0].severity == "warn"


def test_orphans_ignores_unused_self_and_secondary_foreign_keys(tmp_path: Path) -> None:
    path = tmp_path / "fk_edges.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE posts (
            id INTEGER PRIMARY KEY,
            parent_id INTEGER REFERENCES posts(id),
            score INTEGER
        );
        INSERT INTO posts VALUES (1, NULL, 10), (2, 1, 5), (3, 999, 3);

        CREATE TABLE players (
            api_id INTEGER PRIMARY KEY,
            alt_id INTEGER UNIQUE
        );
        CREATE TABLE stats (
            id INTEGER PRIMARY KEY,
            api_id INTEGER REFERENCES players(api_id),
            alt_id INTEGER REFERENCES players(alt_id),
            rating INTEGER
        );
        INSERT INTO players VALUES (1, 100), (2, 200);
        INSERT INTO stats VALUES (1, 1, 100, 80), (2, 2, 999, 90);
        """
    )
    conn.commit()
    conn.close()

    findings = _findings(
        path,
        _cases(
            {
                "id": "self_fk_unused",
                "reference_sql": "SELECT count(id) FROM posts WHERE score < 20",
                "compare": "scalar",
            },
            {
                "id": "self_fk_used",
                "reference_sql": "SELECT count(DISTINCT parent_id) FROM posts",
                "compare": "scalar",
            },
            {
                "id": "secondary_fk_unused",
                "reference_sql": "SELECT avg(s.rating) FROM players p JOIN stats s ON p.api_id = s.api_id",
                "compare": "scalar",
            },
            {
                "id": "using_join_orphan",
                "reference_sql": "SELECT count(*) FROM stats s LEFT JOIN players p USING (alt_id)",
                "compare": "scalar",
            },
        ),
    )
    assert findings["self_fk_unused"] == []
    assert findings["self_fk_used"] == ["orphans"]
    assert findings["secondary_fk_unused"] == []
    assert findings["using_join_orphan"] == ["orphans"]
