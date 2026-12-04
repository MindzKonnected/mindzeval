# Evaluating CrewAI SQL Agents with MindzEval

## 1. What this integration does

Connects CrewAI crews (`Crew.kickoff` / `kickoff_async`) to MindzEval. MindzEval extracts structured outputs from `output.json_dict`, `output.pydantic.model_dump()`, or plain `output.raw`, and scores SQL execution, behavior, and AI-judge faithfulness.

## 2. Installation

```bash
pip install mindzeval crewai
```

Save your API key in `.env.mindzeval` or export `OPENAI_API_KEY`.

## 3. Complete runnable agent example

Save as `agent.py`:

```python
import json
import sqlite3
from pathlib import Path
from typing import Literal

from crewai import Agent, Crew, LLM, Process, Task
from crewai.tools import tool
from pydantic import BaseModel

from mindzeval import crewai_adapter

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

class FilmResult(BaseModel):
    status: Literal["answer", "clarify", "decline"]
    answer: str
    sql: str | None = None
    reason: str | None = None

@tool("run_films_sql")
def run_films_sql(sql: str) -> str:
    """Run one read-only SQLite SELECT query against films(id, title, genre, country)."""
    db = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    try:
        cur = db.execute(sql.strip().rstrip(";"))
        cols = [c[0] for c in cur.description] if cur.description else []
        rows = [list(r) for r in cur.fetchall()]
        return json.dumps({"sql": sql, "columns": cols, "rows": rows})
    finally:
        db.close()

def build_crew(params: dict | None = None) -> Crew:
    model = (params or {}).get("model") or "openai/gpt-4o-mini"
    analyst = Agent(
        role="Films SQL Analyst",
        goal="Answer questions about films using run_films_sql.",
        backstory="SQLite specialist for table films(id, title, genre, country).",
        tools=[run_films_sql],
        llm=LLM(model=model, temperature=0),
    )
    task = Task(
        description="History:\n{history}\n\nQuestion: {question}",
        expected_output="FilmResult with status, answer, sql, and optional reason.",
        agent=analyst,
        output_pydantic=FilmResult,
    )
    return Crew(agents=[analyst], tasks=[task], process=Process.sequential)

ensure_db()

# Built-in helper: accepts a Crew instance OR a build_crew factory for safe concurrency
answer = crewai_adapter(build_crew)
```

## 4. Built-in helper vs. generic Python adapter

### Built-in helper (`crewai_adapter`)

```python
from mindzeval import crewai_adapter

answer = crewai_adapter(build_crew)
```

- Accepts either a `Crew` instance or a factory `build_crew(params)` (recommended when `concurrency > 1`).
- Formats `question` and `history` into `kickoff(inputs=...)` automatically (customizable via `question_key`, `history_key`, or `input_builder`).
- Reads `output.json_dict`, `output.pydantic.model_dump()`, and `output.raw` without crashing when structured output is absent.

### Generic `type: python` adapter (alternative)

```python
def answer(question, params):
    output = build_crew(params).kickoff(inputs={"question": question})
    data = output.json_dict or (
        output.pydantic.model_dump() if getattr(output, "pydantic", None) else {}
    )
    return {"answer": output.raw, "sql": data.get("sql"), "rows": data.get("rows")}
```

**When to use which:** Use `crewai_adapter` for crews using `output_pydantic`, `output_json`, or standard `raw` responses; use a custom Python adapter if you pull SQL from external tool-event callbacks instead of final task output.

## 5. `mindzeval.yaml` configuration

```yaml
project: crewai-films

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

  - id: out_of_scope
    question: What is the weather in Madrid?
    expect: {behavior: decline}
```

## 7. Expected output

```text
MINDZEVAL  crewai-films
turns 2   scored 2   passed 2   failed 0   not scored 0   blocked 0

  pass rate            100.0%
  execution accuracy   100.0%   (1/1)
  behavior accuracy    100.0%
```

## 8. Troubleshooting

- **Structured fields missing (`sql` is `None`):** Add `output_pydantic=...` or `output_json=...` to your final CrewAI `Task` so the executed SQL is preserved in the output object.
- **Concurrent runs conflict:** Pass a factory function `crewai_adapter(build_crew)` instead of a single shared `Crew` object.

## 9. Complete runnable example

See the full runnable project in [mindzeval-integration-examples/crewai](https://github.com/MindzKonnected/mindzeval-integration-examples/tree/main/crewai).
