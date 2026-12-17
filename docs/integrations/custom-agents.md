# Evaluating Custom Python and HTTP Agents with MindzEval

## 1. What this integration does

MindzEval's built-in `PythonAdapter` (`type: python`) and `HttpAdapter` (`type: http`) remain the universal foundation for any custom Python agent, proprietary SDK, or non-Python service (TypeScript, Go, Java, internal REST APIs) without requiring any framework integration helper.

## 2. Installation

```bash
pip install mindzeval
# Optional PostgreSQL driver:
pip install "mindzeval[postgres]"
```

## 3. Complete runnable Python example

Save as `agent.py`:

```python
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent / "films.db"

def answer(question: str, history: list[dict], params: dict) -> dict:
    # Replace this function body with your own SQL generation logic.
    if "weather" in question.lower():
        return {"answer": "I only answer questions about films.", "status": "decline", "reason": "OUT_OF_DOMAIN"}
    sql = "SELECT id FROM films WHERE genre = 'Sci-Fi' AND country = 'Spain'"
    return {"answer": "Returning matching Spanish sci-fi films.", "sql": sql, "status": "answer"}
```

MindzEval injects whichever of `question`, `history`, `session_id`, `case_id`, `turn`, and `params` (or a single `request: AgentRequest`) your function declares. Both `def` and `async def` are supported.

## 4. Built-in helper vs. generic Python / HTTP adapters

| Integration style | Config `agent.type` | Best for |
|---|---|---|
| Framework helper (`langgraph_adapter`, `langchain_sql_adapter`, `llamaindex_adapter`, `crewai_adapter`, `openai_agents_adapter`, `pydantic_ai_adapter`, `google_adk_adapter`, `cortex_analyst_adapter`, `databricks_genie_adapter`, `dbt_semantic_adapter`, `cube_adapter`) | `python` | Standard agent SDKs and semantic-layer APIs with minimal glue |
| Generic Python function | `python` | Custom Python agents, bespoke state extraction, custom `usage` / `trace` logging |
| HTTP endpoint | `http` | Agents deployed as microservices or written in TypeScript, Go, Java, etc. |
| MCP server / agent (`pip install "mindzeval[mcp]"`) | `mcp` | Model Context Protocol servers over `stdio`, `http`, or `sse` |
| Saved batch outputs | `outputs` | Offline `outputs.jsonl` exports from batch pipelines |

### HTTP-based agents

Point `mindzeval.yaml` directly at any REST endpoint (`retries`, `timeout_s`, and `requests_per_minute` handle backoff and throttling automatically):

```yaml
project: http-agent

agent:
  type: http
  url: https://agent.internal/v1/ask
  headers:
    Authorization: "Bearer ${AGENT_TOKEN}"
  body:
    input: "{question}"
    messages: "{history}"
    thread_id: "{session_id}"
    model: "{params.model}"
  response:
    answer: output.text
    sql: output.sql
    rows: output.rows
    columns: output.columns
    status: output.state
    status_map: {NEEDS_INPUT: clarify, REFUSED: decline, OK: answer}
```

## 5. `mindzeval.yaml` configuration (Python)

```yaml
project: custom-python-agent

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
    question: What's the weather today?
    expect: {behavior: decline}
```

## 7. Expected output

```text
MINDZEVAL  custom-python-agent
turns 2   scored 2   passed 2   failed 0   not scored 0   blocked 0

  pass rate            100.0%
  execution accuracy   100.0%   (1/1)
  behavior accuracy    100.0%
```

## 8. Troubleshooting

- **`the agent function must accept 'question'`:** Rename your first parameter to `question` (or take a single `request: AgentRequest` parameter).
- **Unknown response key rejected (`extra_forbidden`):** Put extra debugging keys in `metadata` rather than top-level response fields (see [agent-response.md](../reference/agent-response.md)).

## 9. Complete runnable examples

See runnable framework projects in [mindzeval-integration-examples](https://github.com/MindzKonnected/mindzeval-integration-examples) and the HTTP/outputs reference in [connecting-agents.md](../guides/connecting-agents.md).
