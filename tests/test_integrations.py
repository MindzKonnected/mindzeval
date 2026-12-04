"""Unit and integration tests for zero-dependency framework helpers in mindzeval.integrations."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from dataclasses import dataclass
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from mindzeval import (
    AgentResponse,
    Behavior,
    crewai_adapter,
    langchain_sql_adapter,
    langgraph_adapter,
    llamaindex_adapter,
)
from mindzeval.adapters import (
    AgentError,
    AgentErrorKind,
    AgentRequest,
    HttpAdapter,
    Message,
    PythonAdapter,
)
from mindzeval.schema.config import HttpAgentConfig

REQ = AgentRequest(
    question="Just the ones from Spain",
    history=[
        Message("user", "Show me sci-fi films"),
        Message("assistant", "Found 40 sci-fi films."),
    ],
    session_id="sess-42",
    case_id="case-1",
    turn=1,
    params={"model": "gpt-4o-mini"},
)


def run(coro: Any) -> Any:
    return asyncio.run(coro)


# ---------------------------------------------------------------------------
# 1. Zero-dependency import check
# ---------------------------------------------------------------------------


def test_integrations_import_without_framework_packages() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "\n".join(
                [
                    "import sys",
                    "for m in ('langchain', 'langgraph', 'llama_index', 'crewai'):",
                    "    sys.modules[m] = None",
                    "import mindzeval, mindzeval.integrations",
                    "assert hasattr(mindzeval, 'langgraph_adapter')",
                    "assert hasattr(mindzeval, 'langchain_sql_adapter')",
                    "assert hasattr(mindzeval, 'llamaindex_adapter')",
                    "assert hasattr(mindzeval, 'crewai_adapter')",
                ]
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 2. LangGraph adapter (stateful vs stateless, rows, tool fallback)
# ---------------------------------------------------------------------------


def test_langgraph_stateless_and_stateful_no_duplicate_history() -> None:
    seen_stateless: list[tuple[Any, Any]] = []
    seen_stateful: list[tuple[Any, Any]] = []

    class FakeStatelessGraph:
        def invoke(
            self, state: dict[str, Any], config: dict[str, Any] | None = None
        ) -> dict[str, Any]:
            seen_stateless.append((state, config))
            return {
                "messages": [type("Msg", (), {"content": "Found 8 films."})()],
                "sql": "SELECT id FROM films WHERE country = 'Spain'",
                "rows": [{"id": 1}, {"id": 2}],
                "status": "answer",
            }

    class FakeStatefulGraph:
        async def ainvoke(
            self, state: dict[str, Any], config: dict[str, Any] | None = None
        ) -> dict[str, Any]:
            seen_stateful.append((state, config))
            return {
                "messages": [type("Msg", (), {"content": "Which country?"})()],
                "status": "clarify",
                "reason": "AMBIGUOUS",
            }

    res_stateless = run(
        PythonAdapter(langgraph_adapter(FakeStatelessGraph(), stateful=False)).call(REQ)
    )
    assert res_stateless.answer == "Found 8 films."
    assert res_stateless.sql == "SELECT id FROM films WHERE country = 'Spain'"
    assert res_stateless.rows == [{"id": 1}, {"id": 2}]
    assert res_stateless.status is Behavior.ANSWER
    sent_msgs = seen_stateless[0][0]["messages"]
    assert sent_msgs == [
        ("user", "Show me sci-fi films"),
        ("assistant", "Found 40 sci-fi films."),
        ("user", "Just the ones from Spain"),
    ]
    assert seen_stateless[0][1] == {"configurable": {"model": "gpt-4o-mini"}}

    res_stateful = run(
        PythonAdapter(langgraph_adapter(FakeStatefulGraph(), stateful=True)).call(REQ)
    )
    assert res_stateful.answer == "Which country?"
    assert res_stateful.sql is None
    assert res_stateful.status is Behavior.CLARIFY
    assert res_stateful.reason == "AMBIGUOUS"
    # Stateful graph gets ONLY the new question and thread_id = session_id
    assert seen_stateful[0][0]["messages"] == [("user", "Just the ones from Spain")]
    assert seen_stateful[0][1] == {"configurable": {"model": "gpt-4o-mini", "thread_id": "sess-42"}}


def test_langgraph_prevents_trailing_duplicate_history_and_extracts_tool_sql() -> None:
    class FakeToolGraph:
        def invoke(self, state: dict[str, Any]) -> dict[str, Any]:
            ai_msg = type(
                "AIMsg",
                (),
                {
                    "content": "Total is 8.",
                    "tool_calls": [
                        {"name": "sql_db_query", "args": {"query": "SELECT COUNT(*) FROM films"}}
                    ],
                },
            )()
            return {"messages": [ai_msg], "rows": [[8]], "columns": ["cnt"]}

    dup_req = AgentRequest(
        question="Count?",
        history=[Message("user", "Count?")],
        session_id="s-dup",
    )
    seen: list[Any] = []
    adapter = langgraph_adapter(
        FakeToolGraph(),
        stateful=False,
        input_builder=lambda q, h, p: seen.append(h) or {"messages": [("user", q)]},
    )
    res = run(PythonAdapter(adapter).call(dup_req))
    assert seen == [[dict(role="user", content="Count?")]]
    assert res.sql == "SELECT COUNT(*) FROM films"
    assert res.rows == [{"cnt": 8}]


# ---------------------------------------------------------------------------
# 3. LangChain SQL adapter (sync/async + varied intermediate_steps)
# ---------------------------------------------------------------------------


@dataclass
class _Action:
    tool: str
    tool_input: Any


def test_langchain_sql_adapter_sync_async_and_step_formats() -> None:
    class SyncAgent:
        def invoke(self, payload: dict[str, Any]) -> dict[str, Any]:
            assert "Previous conversation:" in payload["input"]
            return {
                "output": "There are 8 Spanish sci-fi films.",
                "intermediate_steps": [
                    ("bad-step",),
                    (_Action("sql_db_list_tables", ""), "films"),
                    (_Action("sql_db_query", '{"query": "SELECT 1"}'), "1"),
                    (
                        _Action(
                            "sql_db_query",
                            {"query": "SELECT id FROM films WHERE country = 'Spain'"},
                        ),
                        "8",
                    ),
                ],
            }

    class AsyncAgent:
        async def ainvoke(self, payload: dict[str, Any]) -> dict[str, Any]:
            return {
                "output": "Count is 5.",
                "intermediate_steps": [
                    ({"tool": "sql_db_query", "tool_input": "SELECT COUNT(*) FROM films"}, "5"),
                ],
            }

    res_sync = run(PythonAdapter(langchain_sql_adapter(SyncAgent())).call(REQ))
    assert res_sync.answer == "There are 8 Spanish sci-fi films."
    assert res_sync.sql == "SELECT id FROM films WHERE country = 'Spain'"
    assert res_sync.status is Behavior.ANSWER

    res_async = run(PythonAdapter(langchain_sql_adapter(AsyncAgent())).call(REQ))
    assert res_async.answer == "Count is 5."
    assert res_async.sql == "SELECT COUNT(*) FROM films"


def test_langchain_missing_steps_and_empty_error() -> None:
    class NoSqlAgent:
        def invoke(self, payload: dict[str, Any]) -> dict[str, Any]:
            return {"output": "I cannot verify that.", "intermediate_steps": None}

    class BadAgent:
        def invoke(self, payload: dict[str, Any]) -> dict[str, Any]:
            return {}

    res = run(PythonAdapter(langchain_sql_adapter(NoSqlAgent())).call(REQ))
    assert res.answer == "I cannot verify that."
    assert res.sql is None

    with pytest.raises(AgentError) as exc_info:
        run(PythonAdapter(langchain_sql_adapter(BadAgent())).call(REQ))
    assert exc_info.value.kind is AgentErrorKind.INVALID_RESPONSE


# ---------------------------------------------------------------------------
# 4. LlamaIndex adapter (QueryEngine + Workflow)
# ---------------------------------------------------------------------------


def test_llamaindex_query_engine_sync_async_and_missing_metadata() -> None:
    class FakeResponse:
        def __init__(self, text: str, metadata: dict[str, Any] | None = None) -> None:
            self.response = text
            self.metadata = metadata

        def __str__(self) -> str:
            return self.response

    class SyncEngine:
        def query(self, q: str) -> FakeResponse:
            return FakeResponse(
                "8 films match.",
                metadata={
                    "sql_query": "SELECT id FROM films WHERE country = 'Spain'",
                    "rows": [{"id": 1}],
                },
            )

    class AsyncEngineMissingMeta:
        async def aquery(self, q: str) -> FakeResponse:
            return FakeResponse("Could not generate SQL.", metadata=None)

    res_sync = run(PythonAdapter(llamaindex_adapter(SyncEngine())).call(REQ))
    assert res_sync.answer == "8 films match."
    assert res_sync.sql == "SELECT id FROM films WHERE country = 'Spain'"
    assert res_sync.rows == [{"id": 1}]

    res_missing = run(PythonAdapter(llamaindex_adapter(AsyncEngineMissingMeta())).call(REQ))
    assert res_missing.answer == "Could not generate SQL."
    assert res_missing.sql is None


def test_llamaindex_workflow_with_start_event_and_stop_event() -> None:
    @dataclass
    class CustomStart:
        prompt: str
        model: str | None

    @dataclass
    class FakeStopEvent:
        result: dict[str, Any]

    class FakeWorkflow:
        async def run(self, **kwargs: Any) -> FakeStopEvent:
            ev = kwargs["start_event"]
            assert isinstance(ev, CustomStart)
            assert ev.model == "gpt-4o-mini"
            return FakeStopEvent(
                result={
                    "answer": "Done.",
                    "sql": "SELECT 42",
                    "status": "answer",
                }
            )

    adapter = llamaindex_adapter(
        FakeWorkflow(),
        start_event_factory=lambda q, h, p: CustomStart(prompt=q, model=p.get("model")),
    )
    res = run(PythonAdapter(adapter).call(REQ))
    assert res.answer == "Done."
    assert res.sql == "SELECT 42"
    assert res.status is Behavior.ANSWER


def test_llamaindex_workflow_loop_bound_run_handler() -> None:
    class LoopBoundWorkflow:
        # Mirrors LlamaIndex Workflow.run(): sync method returning an awaitable handler
        # that requires an active asyncio running loop when called.
        def run(self, **kwargs: Any) -> Any:
            loop = asyncio.get_running_loop()

            async def _finish() -> dict[str, Any]:
                assert loop is asyncio.get_running_loop()
                return {
                    "answer": f"Loop OK: {kwargs['question']}",
                    "sql": "SELECT 1",
                    "status": "answer",
                }

            return _finish()

    res = run(PythonAdapter(llamaindex_adapter(LoopBoundWorkflow())).call(REQ))
    assert res.answer == f"Loop OK: {REQ.question}"
    assert res.sql == "SELECT 1"


# ---------------------------------------------------------------------------
# 5. CrewAI adapter (json_dict, pydantic, factory, failure)
# ---------------------------------------------------------------------------


def test_crewai_adapter_pydantic_json_dict_raw_and_factory() -> None:
    class FilmSchema(BaseModel):
        sql: str
        rows: list[dict[str, Any]]
        status: str = "answer"

    @dataclass
    class CrewOut:
        raw: str
        json_dict: dict[str, Any] | None = None
        pydantic: BaseModel | None = None

    class PydanticCrew:
        def kickoff(self, inputs: dict[str, Any]) -> CrewOut:
            assert inputs["question"] == REQ.question
            assert "Show me sci-fi films" in inputs["history"]
            return CrewOut(
                raw="Found 2 films.",
                pydantic=FilmSchema(sql="SELECT id FROM films", rows=[{"id": 1}, {"id": 2}]),
            )

    class JsonDictAsyncCrew:
        async def kickoff_async(self, inputs: dict[str, Any]) -> CrewOut:
            return CrewOut(
                raw="3 rows",
                json_dict={"sql": "SELECT 3", "status": "answer"},
            )

    res_factory = run(PythonAdapter(crewai_adapter(lambda params: PydanticCrew())).call(REQ))
    assert res_factory.answer == "Found 2 films."
    assert res_factory.sql == "SELECT id FROM films"
    assert res_factory.rows == [{"id": 1}, {"id": 2}]

    res_async = run(PythonAdapter(crewai_adapter(JsonDictAsyncCrew())).call(REQ))
    assert res_async.answer == "3 rows"
    assert res_async.sql == "SELECT 3"


# ---------------------------------------------------------------------------
# 6. Custom callbacks, failure handling, and generic Python/HTTP compatibility
# ---------------------------------------------------------------------------


def test_custom_output_extractor_and_failure_modes() -> None:
    class CustomEngine:
        def query(self, q: str) -> dict[str, Any]:
            return {"text_out": "Custom 7", "generated_sql": "SELECT 7"}

    adapter = llamaindex_adapter(
        CustomEngine(),
        output_extractor=lambda raw: AgentResponse(
            answer=raw["text_out"], sql=raw["generated_sql"], status=Behavior.ANSWER
        ),
    )
    res = run(PythonAdapter(adapter).call(REQ))
    assert res.answer == "Custom 7"
    assert res.sql == "SELECT 7"

    class CrashingAgent:
        def invoke(self, payload: dict[str, Any]) -> None:
            raise RuntimeError("upstream failed")

    with pytest.raises(AgentError) as exc_crash:
        run(PythonAdapter(langchain_sql_adapter(CrashingAgent())).call(REQ))
    assert exc_crash.value.kind is AgentErrorKind.CRASH

    with pytest.raises(AgentError) as exc_bad_obj:
        run(PythonAdapter(crewai_adapter(object())).call(REQ))
    assert exc_bad_obj.value.kind is AgentErrorKind.CRASH


def test_generic_python_and_http_adapters_remain_compatible() -> None:
    def plain_fn(question: str) -> dict[str, Any]:
        return {"answer": f"Echo: {question}", "sql": "SELECT 1", "status": "answer"}

    res_py = run(PythonAdapter(plain_fn).call(REQ))
    assert res_py.answer == f"Echo: {REQ.question}"
    assert res_py.sql == "SELECT 1"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        return httpx.Response(
            200,
            json={"answer": body["question"], "sql": "SELECT 2", "status": "answer"},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cfg = HttpAgentConfig(type="http", url="https://agent.example/ask")
    res_http = run(HttpAdapter(cfg, client=client).call(REQ))
    assert res_http.answer == REQ.question
    assert res_http.sql == "SELECT 2"
