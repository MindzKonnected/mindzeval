# Evaluating LangChain SQL Agents with MindzEval

## 1. What this integration does

Connects a LangChain SQL agent (`create_sql_agent` + `SQLDatabaseToolkit`, or any LangChain `AgentExecutor`/runnable) to MindzEval without altering the agent's prompts or chains. MindzEval automatically extracts the final answer and the executed SQL query from `intermediate_steps` (or chat `messages` tool calls), replays the SQL in read-only mode, and scores execution accuracy, uncapped accuracy, safety, and AI-judge faithfulness.

## 2. Installation

```bash
pip install mindzeval langchain langchain-community langchain-openai
```

Save your OpenAI API key once in `.env.mindzeval` (auto-loaded by MindzEval) or export it in your shell:

```bash
export OPENAI_API_KEY="your-key"
```

## 3. Complete runnable agent example

Save as `agent.py` (creates a small `films.db` SQLite database on first import):

```python
import sqlite3
from pathlib import Path

from langchain_community.agent_toolkits import create_sql_agent
from langchain_community.utilities import SQLDatabase
from langchain_openai import ChatOpenAI
from sqlalchemy import create_engine

from mindzeval import langchain_sql_adapter

DB_PATH = Path(__file__).parent / "films.db"

def ensure_db() -> None:
    if DB_PATH.exists():
        return
    db = sqlite3.connect(DB_PATH)
    db.execute(
        "CREATE TABLE films (id INTEGER PRIMARY KEY, title TEXT, genre TEXT, country TEXT, release_year INTEGER)"
    )
    db.executemany(
        "INSERT INTO films VALUES (?, ?, ?, ?, ?)",
        [
            (1, "Solaris Two", "Sci-Fi", "Spain", 2021),
            (2, "Madrid Midnight", "Drama", "Spain", 2019),
            (3, "Orbit Zero", "Sci-Fi", "Spain", 2023),
            (4, "Tokyo Echo", "Sci-Fi", "Japan", 2022),
        ],
    )
    db.commit()
    db.close()

ensure_db()
engine = create_engine(f"sqlite:///file:{DB_PATH}?mode=ro&uri=true")
sql_db = SQLDatabase(engine=engine)
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
sql_agent = create_sql_agent(
    llm=llm,
    db=sql_db,
    agent_type="tool-calling",
    top_k=50,
    agent_executor_kwargs={"return_intermediate_steps": True},
)

# Built-in helper: wraps sql_agent as a MindzEval adapter
answer = langchain_sql_adapter(sql_agent)
```

## 4. Built-in helper vs. generic Python adapter

### Built-in helper (`langchain_sql_adapter`)

```python
from mindzeval import langchain_sql_adapter

answer = langchain_sql_adapter(sql_agent)
```

- Handles sync (`invoke`) and async (`ainvoke`) LangChain agents.
- Prepends conversation `history` automatically across multi-turn cases (or accepts `history_key="chat_history"` / custom `input_builder`).
- Extracts executed SQL from `intermediate_steps` (`sql_db_query`) or `messages` tool calls, even when `tool_input` is a JSON string, raw string, or `{"query": "..."}` dict.
- Supports custom `output_extractor` for non-standard outputs.

### Generic `type: python` adapter (alternative)

Use a plain Python function when you want custom `[CLARIFY]` / `[DECLINE]` behavior tags, LangChain token usage callbacks, or custom trace logging:

```python
def answer(question, history):
    prompt = question if not history else f"History: {history}\nQuestion: {question}"
    result = sql_agent.invoke({"input": prompt})
    sql = None
    for action, _obs in result.get("intermediate_steps", []):
        if getattr(action, "tool", None) == "sql_db_query":
            ti = getattr(action, "tool_input", {})
            sql = ti["query"] if isinstance(ti, dict) and "query" in ti else ti
    return {"answer": result.get("output", ""), "sql": sql, "status": "answer"}
```

**When to use which:** Start with `langchain_sql_adapter` for standard `create_sql_agent` / `AgentExecutor` pipelines; write a custom Python `answer(...)` function when your app parses custom status markers, custom metrics, or multi-step callbacks.

## 5. `mindzeval.yaml` configuration

```yaml
project: langchain-films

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

  - id: japan_scifi_count
    question: How many sci-fi films are from Japan?
    compare: scalar
    reference_sql: SELECT COUNT(*) FROM films WHERE genre = 'Sci-Fi' AND country = 'Japan'
```

## 7. Expected output

Run:

```bash
mindzeval lint
mindzeval validate
mindzeval run
```

```text
MINDZEVAL  langchain-films
turns 2   scored 2   passed 2   failed 0   not scored 0   blocked 0

  pass rate            100.0%
  execution accuracy   100.0%   (2/2)
  behavior accuracy    100.0%
```

## 8. Troubleshooting

- **`sql` is missing (`answered_without_query`):** Ensure `agent_executor_kwargs={"return_intermediate_steps": True}` is set on `create_sql_agent`.
- **Custom SQL tool name:** Pass `query_tools=("my_sql_tool",)` to `langchain_sql_adapter(sql_agent, query_tools=("my_sql_tool",))`.
- **Strict Gemini/proxy endpoints:** Set `use_responses_api=False` on `ChatOpenAI` and pass a custom prompt ending with `HumanMessage` + `MessagesPlaceholder("agent_scratchpad")` if using non-OpenAI chat endpoints.

## 9. Complete runnable example

See the full runnable project in [mindzeval-integration-examples/langchain](https://github.com/MindzKonnected/mindzeval-integration-examples/tree/main/langchain).
