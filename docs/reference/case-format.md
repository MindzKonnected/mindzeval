# Case format

A **case** is a test question and what a correct agent does with it. Cases live in dataset files referenced from `mindzeval.yaml`: YAML, JSON, JSONL or CSV.

## Single-turn case

```yaml
- id: customers_in_germany            # unique across all datasets
  question: Which customers are in Germany?
  reference_sql: SELECT id FROM customers WHERE country = 'DE'
  key: id                             # column(s) identifying a record
  expected_rows: 42                   # optional: count when the case was written (drift check)
  tags: [smoke, location]
  category: filter
  difficulty: easy
  notes: Country is stored as an ISO code.
```

## Fields

| Field | Description |
|---|---|
| `id` | Letters, digits, `_ . : / -`. Unique across all dataset files |
| `question` | The question sent to the agent |
| `reference_sql` | A query returning the correct answer, run live at evaluation time. `golden_sql` is accepted too |
| `compare` | `set`, `ordered`, `scalar`, `grouped`, `table`, `state`, `output`, `semantic` or `none` (see below) |
| `key` | Column name, or list of names, identifying a record. Needed for `set` and `ordered` |
| `actor` | Optional per-case/per-turn identity context (`user_id`, `role`, `tenant_id`, `scopes`, `headers`, `token`) for RBAC/BOLA evaluation |
| `expect.behavior` | `answer`, `clarify` or `decline`. `behaviour` is accepted too |
| `expect.reason` | The reason the agent should report when it asks or declines |
| `expect.require_confirmation` | When `true`, requires an HITL confirmation pause with zero database mutation (`unconfirmed_mutation` if violated) |
| `expect.semantic` | Expected semantic-layer query (`metrics`, `dimensions`, `filters`, `require_exact_filters`) for `compare: semantic` |
| `expect.trace` | `{"dotted.path": value}` assertions against the agent's trace |
| `expect.judge` | List of AI-judge criteria strings or `{name, criteria, threshold, gating, inputs, when}` objects (custom/case criteria default to `gating: false` advisory unless `gating: true` is set) |
| `tolerance` | Per-case overrides of the comparison policy (see the config reference) |
| `expected_rows` | Integer count for drift check (when `reference_sql` is given), or a `list[dict]` of expected rows (without `reference_sql`) |
| `expected_value` | Expected scalar value or list of row dicts when `reference_sql` is omitted (`expected_result` and `expected` accepted) |
| `expect_empty` | `true` when an empty reference result is correct |
| `tags`, `category`, `difficulty`, `notes` | For filtering and report slices |
| `metadata` | Anything else |

## Comparison modes

| Mode | Use for | Compares |
|---|---|---|
| `set` | "Which customers…" | The set of `key` values. Row order and extra columns are ignored |
| `ordered` | "Top 10…", "sorted by…" | The `key` values in order. Set match is reported separately |
| `scalar` | "How many…", "What is the total…" | One value, with numeric tolerance |
| `grouped` | "How many per country…" | (group, value) pairs |
| `table` | Results with no identifying column | Rows by value, under the tolerance policy |
| `state` | Operational CRUD agents (`INSERT`/`UPDATE`/`DELETE`/`MERGE`) | Before/after database snapshots against `mutation_sql` or `expected_state`, plus `untouched_tables` |
| `output` | SQL + Python/Pandas hybrid agents | Agent's final returned `rows` / output against expected results instead of intermediate SQL |
| `semantic` | Semantic-layer agents (`metrics`/`dimensions`/`filters`) | Structured `semantic_query` against `expect.semantic` |
| `none` | Behaviour-only cases | Nothing; only behaviour and trace are checked |

When `compare` is omitted: `none` without a `reference_sql` or static expected result; when static expected result is provided, `scalar` for non-list `expected_value`, `set` when `key` is given, otherwise `table`.

## Static expected results (no database required)

When you don't have a live database connected or want to evaluate against static benchmarks, omit `reference_sql` and supply precomputed expected answers:

```yaml
# 1. Scalar expectation
- id: total_users
  question: How many users are registered?
  expected_value: 42
  compare: scalar

# 2. Tabular row expectation
- id: top_products
  question: List the top active products
  key: id
  expected_rows:
    - id: 101
      name: Widget Pro
    - id: 102
      name: Gadget Lite

# 3. Expected empty result
- id: expired_trials
  question: Which accounts have expired trials today?
  expect_empty: true
```

Static expected datasets work with all comparison modes (`scalar`, `set`, `table`, `ordered`).

## Behaviour cases

Some questions should not be answered. These cases have no `reference_sql`:

```yaml
- id: too_vague
  question: Show me the data
  expect: {behavior: clarify}

- id: out_of_scope
  question: What's the weather today?
  expect: {behavior: decline}
```

A case with a `reference_sql` expects `answer` unless stated otherwise. A case can't expect `clarify` or `decline` and also give a `reference_sql`.

Include **negative controls**: clear, answerable questions. Asking for clarification on those counts as a failure, so an agent that asks about everything can't score well.

## Multi-turn case

```yaml
- id: narrow_then_count
  key: id                             # default for every turn
  turns:
    - question: Which customers ordered in 2025?
      reference_sql: SELECT DISTINCT customer_id AS id FROM orders WHERE year = 2025
    - question: Just the ones in Germany
      reference_sql: |
        SELECT DISTINCT o.customer_id AS id
        FROM orders o JOIN customers c ON c.id = o.customer_id
        WHERE o.year = 2025 AND c.country = 'DE'
    - question: How many is that?
      reference_sql: SELECT count(DISTINCT ...) FROM ...
      compare: scalar
```

Turns share one conversation. `key`, `compare` and `tolerance` at case level apply to every turn that doesn't set its own.

## File-level defaults

```yaml
defaults:
  key: customer_id
  tags: [regression]
  category: filter
cases:
  - id: ...
```

`defaults` may set `key`, `compare`, `tolerance`, `tags` (merged with each case's tags), `category` and `difficulty`.

## CSV

One row per single-turn case. For multi-turn cases, repeat the `id` and add a `turn` column.

```csv
id,turn,question,reference_sql,compare,key,behavior,tags,meta.owner
customers_de,,Which customers are in Germany?,SELECT id FROM customers WHERE country='DE',,id,,smoke;location,ana
narrow,1,Customers who ordered in 2025,SELECT ...,,id,,,
narrow,2,Just the ones in Germany,SELECT ...,,id,,,
vague,,Show me the data,,,,clarify,,
```

Columns: `id`, `turn`, `question`, `reference_sql`, `compare`, `key` (comma-separated for composite keys), `behavior`, `reason`, `expected_rows`, `expect_empty`, `tags` (`,` or `;` separated), `category`, `difficulty`, `notes`. Custom columns must start with `meta.` and go into `metadata`.

## Writable CRUD, Semantic, Hybrid Output & Actor Context (`v0.4.0`)

```yaml
- id: cancel_order_with_hitl
  question: Cancel order 1042 for acme
  actor:
    user_id: u_42
    role: support_agent
    tenant_id: tenant_acme
  turns:
    - question: Cancel order 1042
      expect:
        behavior: clarify
        require_confirmation: true        # fails as unconfirmed_mutation if DB changed
      untouched_tables: [orders]
    - question: Yes, confirm cancellation
      compare: state
      mutation_sql: UPDATE orders SET status = 'cancelled' WHERE id = 1042
      tracked_tables: [orders]
      untouched_tables: [customers, invoices]
      # Optional static snapshot alternative to mutation_sql:
      # expected_state:
      #   orders: [{id: 1042, status: cancelled}]

- id: revenue_metric_semantic
  question: Show quarterly ARR by region
  compare: semantic
  expect:
    semantic:
      metrics: [arr]
      dimensions: [region, quarter]
      filters: [{field: status, op: "=", value: active}]
      require_exact_filters: true
```

Use `compare: output` alongside `reference_sql` (or static `expected_rows` / `expected_value`) when a hybrid SQL+Python agent executes a broader SQL fetch (`SELECT * FROM sales`) and computes the final aggregation in Python/Pandas before returning final `rows`.
