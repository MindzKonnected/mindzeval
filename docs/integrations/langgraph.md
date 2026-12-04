# Evaluating LangGraph SQL Agents with MindzEval

## 1. What this integration does

Connects any compiled LangGraph `StateGraph` to MindzEval without changing your graph topology. MindzEval supports both **stateful** graphs backed by a checkpointer (`thread_id`) and **stateless** graphs receiving full conversation history, preventing duplicated turns automatically while extracting `answer`, `sql`, `rows`, `status`, and `reason`.

## 2. Installation

```bash
pip install mindzeval langgraph langchain-core langchain-openai
```

Save your API key in `.env.mindzeval` or export `OPENAI_API_KEY`.

## 3. Complete runnable agent example

Save as `agent.py`:

```python
import sqlite3
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from mindzeval import langgraph_adapter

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

class Plan(BaseModel):
    status: Literal["answer", "clarify", "decline"]
    sql: str | None = None
    message: str = ""
    reason: str | None = None

class State(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    status: str
    reason: str | None
    sql: str | None
    rows: list[dict]

ensure_db()
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

def plan_and_run(state: State):
    plan = llm.with_structured_output(Plan).invoke(
        [
            SystemMessage(
                "Table: films(id, title, genre, country). Write SQLite SELECT queries or clarify/decline."
            ),
            *state["messages"],
        ]
    )
    if plan.status != "answer" or not plan.sql:
        return {"status": plan.status, "reason": plan.reason, "messages": [AIMessage(plan.message)]}
    db = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    cur = db.execute(plan.sql)
    cols = [c[0] for c in cur.description]
    rows = [dict(zip(cols, r)) for r in cur.fetchall()]
    db.close()
    return {"status": "answer", "sql": plan.sql, "rows": rows, "messages": [AIMessage(f"Found {len(rows)} row(s).")]}

builder = StateGraph(State)
builder.add_node("agent", plan_and_run)
builder.add_edge(START, "agent")
builder.add_edge("agent", END)
graph = builder.compile()

# Built-in helper (stateless graph): forwards history across turns
answer = langgraph_adapter(graph, stateful=False)
```

## 4. Built-in helper vs. generic Python adapter

### Built-in helper (`langgraph_adapter`)

- **Stateless graph (no checkpointer):**
  ```python
  answer = langgraph_adapter(graph, stateful=False)
  ```
  Prepends `history` as `[("user", ...), ("assistant", ...)]` + `("user", question)` without duplicating the trailing user message.

- **Stateful graph (`MemorySaver` / Postgres checkpointer):**
  ```python
  answer = langgraph_adapter(graph, stateful=True)
  ```
  Sends **only** `("user", question)` and sets `config={"configurable": {"thread_id": session_id, ...params}}` so multi-turn memory is never duplicated.

- Extracts `answer`, `sql` (from `state["sql"]` or tool calls in `state["messages"]`), `rows`, `status`, and `reason` automatically, or accepts `input_builder` / `output_extractor`.

### Generic `type: python` adapter (alternative)

Use a custom `eval_adapter.py` function when you need custom `trace` dictionaries or complex state remapping:

```python
async def answer(question, history, params):
    messages = [(m["role"], m["content"]) for m in history] + [("user", question)]
    state = await graph.ainvoke(
        {"messages": messages},
        config={"configurable": {"model": params.get("model")}},
    )
    return {
        "answer": state["messages"][-1].content,
        "sql": state.get("sql"),
        "status": state["status"],
        "reason": state.get("reason"),
    }
```

**When to use which:** Use `langgraph_adapter` for standard message-based LangGraph agents (`stateful=True` or `False`); write a custom Python function when exporting custom `trace` paths or custom node metrics.

## 5. `mindzeval.yaml` configuration

```yaml
project: langgraph-films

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
  - id: scifi_then_spain
    turns:
      - question: Show me the sci-fi films
        reference_sql: SELECT id FROM films WHERE genre = 'Sci-Fi'
      - question: Only the ones from Spain
        reference_sql: SELECT id FROM films WHERE genre = 'Sci-Fi' AND country = 'Spain'

  - id: vague_request
    question: Show me the data
    expect: {behavior: clarify}
```

## 7. Expected output

```text
MINDZEVAL  langgraph-films
turns 3   scored 3   passed 3   failed 0   not scored 0   blocked 0

  pass rate            100.0%
  execution accuracy   100.0%   (2/2)
  behavior accuracy    100.0%
```

## 8. Troubleshooting

- **Duplicate conversation turns:** Set `stateful=True` if your graph uses a checkpointer (`MemorySaver`), or `stateful=False` if it does not.
- **Custom state keys:** Override `message_key`, `sql_key`, `rows_key`, `status_key`, or `reason_key` in `langgraph_adapter(...)`.

## 9. Complete runnable example

See the full runnable project in [mindzeval-integration-examples/langgraph](https://github.com/MindzKonnected/mindzeval-integration-examples/tree/main/langgraph).
