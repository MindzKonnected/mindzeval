# Evaluating LlamaIndex SQL Agents with MindzEval

## 1. What this integration does

Connects LlamaIndex `NLSQLTableQueryEngine` instances or event-driven LlamaIndex `Workflow` agents to MindzEval. For query engines, MindzEval automatically reads `response.metadata["sql_query"]` alongside `str(response)`; for workflows, it invokes `workflow.run(...)` and extracts `answer`, `sql`, `rows`, `status`, and `reason`.

## 2. Installation

```bash
pip install mindzeval llama-index-core llama-index-llms-openai sqlalchemy
```

Save your API key in `.env.mindzeval` or export `OPENAI_API_KEY`.

## 3. Complete runnable agent example

Save as `agent.py`:

```python
import sqlite3
from pathlib import Path

from llama_index.core import SQLDatabase
from llama_index.core.query_engine import NLSQLTableQueryEngine
from llama_index.llms.openai import OpenAI
from sqlalchemy import create_engine

from mindzeval import llamaindex_adapter

DB_PATH = Path(__file__).parent / "films.db"

def ensure_db() -> None:
    if DB_PATH.exists():
        return
    db = sqlite3.connect(DB_PATH)
    db.execute(
        "CREATE TABLE films (id INTEGER PRIMARY KEY, title TEXT, genre TEXT, country TEXT)"
    )
    db.executemany(
        "INSERT INTO films VALUES (?, ?, ?, ?)",
        [
            (1, "Solaris Two", "Sci-Fi", "Spain"),
            (2, "Madrid Midnight", "Drama", "Spain"),
            (3, "Orbit Zero", "Sci-Fi", "Spain"),
            (4, "Tokyo Echo", "Sci-Fi", "Japan"),
        ],
    )
    db.commit()
    db.close()

ensure_db()
engine = create_engine(f"sqlite:///file:{DB_PATH}?mode=ro&uri=true")
sql_database = SQLDatabase(engine, include_tables=["films"])
llm = OpenAI(model="gpt-4o-mini", temperature=0)
query_engine = NLSQLTableQueryEngine(sql_database=sql_database, llm=llm)

# Built-in helper: reads str(response) and response.metadata["sql_query"]
answer = llamaindex_adapter(query_engine)
```

## 4. Built-in helper vs. generic Python adapter

### Built-in helper (`llamaindex_adapter`)

- **With `NLSQLTableQueryEngine`:**
  ```python
  answer = llamaindex_adapter(query_engine)
  ```
  Handles `aquery` / `query`, missing `metadata` (`None`), and multi-turn `history` formatting safely.

- **With LlamaIndex `Workflow`:**
  ```python
  answer = llamaindex_adapter(
      workflow,
      start_event_factory=lambda q, h, p: AskEvent(messages=..., model=p.get("model")),
  )
  ```
  Automatically handles `workflow.run(...)`, `StopEvent.result`, and dict/model outputs.

### Generic `type: python` adapter (alternative)

Use a custom function when your workflow accepts custom events or returns extra `trace`/`usage` metadata:

```python
def answer(question):
    response = query_engine.query(question)
    metadata = getattr(response, "metadata", None) or {}
    return {
        "answer": str(response),
        "sql": metadata.get("sql_query"),
        "status": "answer",
    }
```

**When to use which:** Use `llamaindex_adapter` for `NLSQLTableQueryEngine` and standard `Workflow` agents; write a generic Python adapter when mapping complex workflow events or token usage objects.

## 5. `mindzeval.yaml` configuration

```yaml
project: llamaindex-films

agent:
  type: python
  target: agent:answer

database:
  url: sqlite:///films.db

datasets:
  - dataset.yaml

output:
  dir: mindzeval-results
  formats: [csv, json, html]
```

## 6. Sample dataset (`dataset.yaml`)

```yaml
defaults:
  key: id

cases:
  - id: scifi_from_spain
    question: Which sci-fi films are from Spain?
    reference_sql: SELECT id FROM films WHERE genre = 'Sci-Fi' AND country = 'Spain'

  - id: total_films
    question: How many films are in the database?
    compare: scalar
    reference_sql: SELECT COUNT(*) FROM films
```

## 7. Expected output

```text
MINDZEVAL  llamaindex-films
turns 2   scored 2   passed 2   failed 0   not scored 0   blocked 0

  pass rate            100.0%
  execution accuracy   100.0%   (2/2)
  behavior accuracy    100.0%
```

## 8. Troubleshooting

- **Workflow expects a custom `StartEvent` subclass:** Pass `start_event_factory=...` (or `is_workflow=True`) to `llamaindex_adapter`.
- **`metadata` is `None`:** Handled cleanly; MindzEval reports `answered_without_query` rather than crashing so missing SQL stays visible.

## 9. Complete runnable example

See the full runnable project in [mindzeval-integration-examples/llamaindex](https://github.com/MindzKonnected/mindzeval-integration-examples/tree/main/llamaindex).
