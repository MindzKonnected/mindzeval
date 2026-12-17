"""Lightweight, zero-dependency integration helpers for agent frameworks.

This module wraps common SQL agent frameworks (LangGraph, LangChain, LlamaIndex,
CrewAI) into callables compatible with MindzEval's :class:`~mindzeval.adapters.PythonAdapter`.
Nothing outside Python's standard library and MindzEval core schemas is imported, so
``import mindzeval.integrations`` works even when none of these frameworks are installed.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from mindzeval.adapters.base import AgentError, AgentErrorKind
from mindzeval.schema.response import AgentResponse, Behavior

AdapterCallable = Callable[..., Awaitable[dict[str, Any]]]
InputBuilder = Callable[..., Any]
OutputExtractor = Callable[[Any], Mapping[str, Any] | AgentResponse | str]

_DEFAULT_SQL_TOOLS: tuple[str, ...] = ("sql_db_query", "run_sql", "execute_sql", "query_sql")
_SQL_ARG_KEYS: tuple[str, ...] = ("query", "sql", "statement", "command")
_TEXT_ATTRS: tuple[str, ...] = ("content", "text", "raw", "response", "output")


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------


def _callable_accepts(fn: Callable[..., Any], param_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return any(
        name == param_name or p.kind is inspect.Parameter.VAR_KEYWORD
        for name, p in sig.parameters.items()
    )


async def _invoke(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Call a sync or async function cleanly and await any returned awaitable."""
    if inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(
        getattr(fn, "__call__", None)  # noqa: B004 - callable objects
    ):
        return await fn(*args, **kwargs)
    value = await asyncio.to_thread(fn, *args, **kwargs)
    if inspect.isawaitable(value):
        return await value
    return value


async def _invoke_on_loop(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Call an event-loop-bound entrypoint (e.g. LlamaIndex Workflow.run) on the active loop."""
    value = fn(*args, **kwargs)
    if inspect.isawaitable(value):
        return await value
    return value


async def _call_hook(
    hook: Callable[..., Any],
    *,
    question: str,
    history: list[dict[str, str]],
    session_id: str,
    params: dict[str, Any],
) -> Any:
    """Invoke a user-supplied input_builder supporting 1, 3, or 4 positional/keyword args."""
    try:
        sig = inspect.signature(hook)
        positional = [
            p
            for p in sig.parameters.values()
            if p.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varkw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    except (TypeError, ValueError):
        positional = []
        has_varkw = False

    if has_varkw or {p.name for p in positional} <= {
        "question",
        "history",
        "session_id",
        "params",
    }:
        available = {
            "question": question,
            "history": history,
            "session_id": session_id,
            "params": params,
        }
        kwargs = available if has_varkw else {p.name: available[p.name] for p in positional}
        return await _invoke(hook, **kwargs)

    count = len(positional)
    if count == 1:
        return await _invoke(hook, question)
    if count == 2:
        return await _invoke(hook, question, history)
    if count == 3:
        return await _invoke(hook, question, history, params)
    return await _invoke(hook, question, history, session_id, params)


def _format_messages(history: list[dict[str, str]], question: str) -> list[tuple[str, str]]:
    """Build [(role, content), ...] without duplicating a trailing current user turn."""
    messages = [(str(m.get("role", "user")), str(m.get("content", ""))) for m in history]
    if messages and messages[-1] == ("user", question):
        return messages
    return [*messages, ("user", question)]


def _format_history_text(history: list[dict[str, str]], question: str) -> str:
    if not history:
        return question
    turns = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in history)
    return f"Previous conversation:\n{turns}\n\nLatest user question: {question}"


def _as_mapping(obj: Any) -> Mapping[str, Any] | None:
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return obj
    if hasattr(obj, "model_dump") and callable(obj.model_dump):
        dumped = obj.model_dump()
        if isinstance(dumped, Mapping):
            return dumped
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        dumped = obj.to_dict()
        if isinstance(dumped, Mapping):
            return dumped
    return None


def _extract_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        for key in ("answer", "content", "text", "output", "response", "raw"):
            if key in value and value[key] is not None:
                return _extract_text(value[key])
        return None
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping) and item.get("type") == "text" and item.get("text"):
                parts.append(str(item["text"]))
        return "\n".join(parts) if parts else None
    for attr in _TEXT_ATTRS:
        if hasattr(value, attr):
            raw = getattr(value, attr)
            if raw is not None and not callable(raw):
                extracted = _extract_text(raw)
                if extracted is not None:
                    return extracted
    return None


def _parse_sql_from_tool_input(tool_input: Any) -> str | None:
    if isinstance(tool_input, Mapping):
        for key in _SQL_ARG_KEYS:
            val = tool_input.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return None
    if isinstance(tool_input, str):
        stripped = tool_input.strip()
        if not stripped:
            return None
        if stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
            except ValueError:
                return stripped
            if isinstance(parsed, Mapping):
                return _parse_sql_from_tool_input(parsed)
        return stripped
    return None


def _extract_sql_from_steps(steps: Any, tool_names: tuple[str, ...]) -> str | None:
    """Extract the last SQL tool query from LangChain-style ``intermediate_steps``."""
    if not isinstance(steps, Sequence) or isinstance(steps, (str, bytes)):
        return None
    sql: str | None = None
    for step in steps:
        if not isinstance(step, Sequence) or isinstance(step, (str, bytes)) or len(step) < 1:
            continue
        action = step[0]
        if isinstance(action, Mapping):
            tool_name = action.get("tool") or action.get("name")
            tool_input = action.get("tool_input") if "tool_input" in action else action.get("input")
        else:
            tool_name = getattr(action, "tool", None) or getattr(action, "name", None)
            tool_input = getattr(action, "tool_input", None)
            if tool_input is None:
                tool_input = getattr(action, "args", None)
        if tool_name in tool_names:
            candidate = _parse_sql_from_tool_input(tool_input)
            if candidate is not None:
                sql = candidate
    return sql


def _normalize_tool_args(args: Any) -> dict[str, Any]:
    if isinstance(args, Mapping):
        return dict(args)
    if isinstance(args, str):
        stripped = args.strip()
        if stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, Mapping):
                    return dict(parsed)
            except ValueError:
                pass
        return {"input": stripped} if stripped else {}
    return {}


def _extract_tool_calls_from_steps(steps: Any) -> list[dict[str, Any]] | None:
    """Extract normalized ``ToolCall`` dicts from LangChain-style ``intermediate_steps``."""
    if not isinstance(steps, Sequence) or isinstance(steps, (str, bytes)):
        return None
    calls: list[dict[str, Any]] = []
    for step in steps:
        if not isinstance(step, Sequence) or isinstance(step, (str, bytes)) or len(step) < 1:
            continue
        action = step[0]
        obs = step[1] if len(step) > 1 else None
        if isinstance(action, Mapping):
            tool_name = action.get("tool") or action.get("name")
            tool_input = action.get("tool_input") if "tool_input" in action else action.get("input")
        else:
            tool_name = getattr(action, "tool", None) or getattr(action, "name", None)
            tool_input = getattr(action, "tool_input", None)
            if tool_input is None:
                tool_input = getattr(action, "args", None)
        if not isinstance(tool_name, str) or not tool_name.strip():
            continue
        obs_str = str(obs) if obs is not None else ""
        err: str | None = None
        if isinstance(obs, Exception):
            err = f"{type(obs).__name__}: {obs}"
        elif obs_str.lower().startswith(("error:", "exception:", "sqlite3.", "sqlalchemy.")):
            err = obs_str[:200]
        calls.append(
            {
                "name": tool_name.strip(),
                "arguments": _normalize_tool_args(tool_input),
                "error": err,
            }
        )
    return calls or None


def _extract_tool_calls_from_messages(messages: Any) -> list[dict[str, Any]] | None:
    """Extract normalized ``ToolCall`` dicts from LangGraph/LangChain chat messages."""
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
        return None
    calls: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for msg in messages:
        tool_calls = (
            msg.get("tool_calls") if isinstance(msg, Mapping) else getattr(msg, "tool_calls", None)
        )
        if isinstance(tool_calls, Sequence):
            for call in tool_calls:
                name = (
                    call.get("name") if isinstance(call, Mapping) else getattr(call, "name", None)
                )
                args = (
                    call.get("args") if isinstance(call, Mapping) else getattr(call, "args", None)
                )
                if args is None and isinstance(call, Mapping):
                    args = call.get("arguments")
                call_id = call.get("id") if isinstance(call, Mapping) else getattr(call, "id", None)
                if not isinstance(name, str) or not name.strip():
                    continue
                entry: dict[str, Any] = {
                    "name": name.strip(),
                    "arguments": _normalize_tool_args(args),
                    "error": None,
                }
                calls.append(entry)
                if isinstance(call_id, str) and call_id:
                    by_id[call_id] = entry
        msg_type = msg.get("type") if isinstance(msg, Mapping) else getattr(msg, "type", None)
        msg_role = msg.get("role") if isinstance(msg, Mapping) else getattr(msg, "role", None)
        if msg_type == "tool" or msg_role == "tool":
            tc_id = (
                msg.get("tool_call_id")
                if isinstance(msg, Mapping)
                else getattr(msg, "tool_call_id", None)
            )
            status = msg.get("status") if isinstance(msg, Mapping) else getattr(msg, "status", None)
            content = _extract_text(msg) or ""
            target = by_id.get(tc_id) if isinstance(tc_id, str) else None
            if target is not None and (
                status == "error" or content.lower().startswith(("error:", "exception:"))
            ):
                target["error"] = content[:200]
    return calls or None


def _extract_sql_from_messages(messages: Any, tool_names: tuple[str, ...]) -> str | None:
    """Extract the last SQL query from LangGraph/LangChain chat messages."""
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
        return None
    for msg in reversed(messages):
        tool_calls = (
            msg.get("tool_calls") if isinstance(msg, Mapping) else getattr(msg, "tool_calls", None)
        )
        if isinstance(tool_calls, Sequence):
            for call in reversed(tool_calls):
                name = (
                    call.get("name") if isinstance(call, Mapping) else getattr(call, "name", None)
                )
                args = (
                    call.get("args") if isinstance(call, Mapping) else getattr(call, "args", None)
                )
                if args is None and isinstance(call, Mapping):
                    args = call.get("arguments")
                if name in tool_names:
                    candidate = _parse_sql_from_tool_input(args)
                    if candidate is not None:
                        return candidate
    return None


def _coerce_rows(rows: Any, columns: Any = None) -> tuple[list[Any] | None, list[str] | None]:
    if not isinstance(rows, list):
        return None, list(columns) if isinstance(columns, list) else None
    if not rows:
        cols = [str(c) for c in columns] if isinstance(columns, list) else None
        return [], cols
    if all(isinstance(r, Mapping) for r in rows):
        dict_rows = [dict(r) for r in rows]
        cols = [str(c) for c in columns] if isinstance(columns, list) else None
        return dict_rows, cols
    if all(isinstance(r, (list, tuple)) for r in rows) and isinstance(columns, list) and columns:
        return [list(r) for r in rows], [str(c) for c in columns]
    return None, None


def _coerce_status(value: Any, default: Behavior | str | None) -> str | None:
    candidate = value if value is not None else default
    if candidate is None:
        return None
    if isinstance(candidate, Behavior):
        return candidate.value
    if isinstance(candidate, str) and candidate.strip():
        return candidate.strip().lower()
    return None


def _finalize_result(
    raw: Any,
    *,
    framework: str,
    default_status: Behavior | str | None = None,
) -> dict[str, Any]:
    """Validate and normalize an extracted framework payload into MindzEval's dict contract."""
    if isinstance(raw, AgentResponse):
        data = raw.model_dump(exclude_none=True)
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise AgentError(
                AgentErrorKind.INVALID_RESPONSE,
                f"{framework} adapter received an empty string response",
            )
        data = {"answer": raw}
    elif isinstance(raw, Mapping):
        data = dict(raw)
    else:
        raise AgentError(
            AgentErrorKind.INVALID_RESPONSE,
            f"{framework} adapter expected a mapping, AgentResponse, or str, got {type(raw).__name__}",
        )

    if data.get("status") is None and default_status is not None:
        coerced_status = _coerce_status(None, default_status)
        if coerced_status is not None:
            data["status"] = coerced_status
    elif data.get("status") is not None:
        coerced_status = _coerce_status(data["status"], None)
        if coerced_status is not None:
            data["status"] = coerced_status

    # Drop optional None keys so MindzEval cleanly treats omitted fields as absent
    cleaned = {k: v for k, v in data.items() if v is not None}
    if not any(k in cleaned for k in ("answer", "sql", "rows")):
        raise AgentError(
            AgentErrorKind.INVALID_RESPONSE,
            f"{framework} output produced neither 'answer', 'sql', nor 'rows'",
        )
    if "answer" in cleaned and not isinstance(cleaned["answer"], str):
        cleaned["answer"] = str(cleaned["answer"])
    if "sql" in cleaned and isinstance(cleaned["sql"], str) and not cleaned["sql"].strip():
        cleaned.pop("sql")
    return cleaned


async def _apply_output_extractor(
    raw_output: Any,
    extractor: OutputExtractor,
    *,
    framework: str,
    default_status: Behavior | str | None,
) -> dict[str, Any]:
    extracted = extractor(raw_output)
    if inspect.isawaitable(extracted):
        extracted = await extracted
    return _finalize_result(extracted, framework=framework, default_status=default_status)


# ---------------------------------------------------------------------------
# Public framework helpers
# ---------------------------------------------------------------------------


def langgraph_adapter(
    graph: Any,
    *,
    stateful: bool = False,
    message_key: str = "messages",
    sql_key: str = "sql",
    rows_key: str = "rows",
    columns_key: str = "columns",
    status_key: str = "status",
    reason_key: str = "reason",
    thread_id_key: str = "thread_id",
    query_tools: tuple[str, ...] = _DEFAULT_SQL_TOOLS,
    default_status: Behavior | str | None = None,
    input_builder: InputBuilder | None = None,
    output_extractor: OutputExtractor | None = None,
) -> AdapterCallable:
    """Wrap a compiled LangGraph graph as a MindzEval ``type: python`` callable.

    Supports both stateful graphs using a checkpointer (``stateful=True``, passing only
    the new turn with ``thread_id=session_id`` so history is never duplicated) and
    stateless graphs (``stateful=False``, prepending ``history``).
    """

    async def answer(
        question: str,
        history: list[dict[str, str]] | None = None,
        session_id: str = "",
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        hist = list(history or [])
        run_params = dict(params or {})

        if input_builder is not None:
            graph_input = await _call_hook(
                input_builder,
                question=question,
                history=[] if stateful else hist,
                session_id=session_id,
                params=run_params,
            )
        elif stateful:
            graph_input = {message_key: [("user", question)]}
        else:
            graph_input = {message_key: _format_messages(hist, question)}

        configurable = dict(run_params)
        if stateful:
            configurable[thread_id_key] = session_id
        config: dict[str, Any] | None = {"configurable": configurable} if configurable else None

        method = getattr(graph, "ainvoke", None) or getattr(graph, "invoke", None)
        if method is None:
            if callable(graph):
                method = graph
            else:
                raise AgentError(
                    AgentErrorKind.CRASH,
                    f"LangGraph object {type(graph).__name__} has neither 'ainvoke' nor 'invoke'",
                )

        if config is not None and _callable_accepts(method, "config"):
            state = await _invoke(method, graph_input, config=config)
        else:
            state = await _invoke(method, graph_input)

        if output_extractor is not None:
            return await _apply_output_extractor(
                state, output_extractor, framework="LangGraph", default_status=default_status
            )

        mapping = _as_mapping(state)
        if mapping is None:
            return _finalize_result(state, framework="LangGraph", default_status=default_status)

        messages = mapping.get(message_key)
        last_message = (
            messages[-1]
            if isinstance(messages, Sequence)
            and not isinstance(messages, (str, bytes))
            and messages
            else None
        )
        text = _extract_text(last_message) or _extract_text(mapping.get("answer"))
        sql = mapping.get(sql_key)
        if not isinstance(sql, str) or not sql.strip():
            sql = _extract_sql_from_messages(messages, query_tools)
        rows, cols = _coerce_rows(mapping.get(rows_key), mapping.get(columns_key))
        tool_calls = mapping.get("tool_calls") or _extract_tool_calls_from_messages(messages)

        payload: dict[str, Any] = {
            "answer": text,
            "sql": sql,
            "rows": rows,
            "columns": cols,
            "status": mapping.get(status_key),
            "reason": mapping.get(reason_key),
            "truncated": mapping.get("truncated"),
            "tool_calls": tool_calls,
        }
        return _finalize_result(payload, framework="LangGraph", default_status=default_status)

    return answer


def langchain_sql_adapter(
    agent: Any,
    *,
    input_key: str = "input",
    history_key: str | None = None,
    include_history: bool = True,
    query_tools: tuple[str, ...] = _DEFAULT_SQL_TOOLS,
    default_status: Behavior | str | None = Behavior.ANSWER,
    input_builder: InputBuilder | None = None,
    output_extractor: OutputExtractor | None = None,
) -> AdapterCallable:
    """Wrap a LangChain SQL agent (such as ``create_sql_agent``) for MindzEval.

    Automatically extracts the final answer and the last executed SQL query from
    ``intermediate_steps`` (or chat ``messages`` tool calls) when available.
    """

    async def answer(
        question: str,
        history: list[dict[str, str]] | None = None,
        session_id: str = "",
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        hist = list(history or [])
        run_params = dict(params or {})

        if input_builder is not None:
            agent_input = await _call_hook(
                input_builder,
                question=question,
                history=hist,
                session_id=session_id,
                params=run_params,
            )
        elif hist and history_key is not None:
            agent_input = {input_key: question, history_key: hist}
        elif hist and include_history:
            agent_input = {input_key: _format_history_text(hist, question)}
        else:
            agent_input = {input_key: question}

        method = getattr(agent, "ainvoke", None) or getattr(agent, "invoke", None)
        if method is None:
            if callable(agent):
                method = agent
            else:
                raise AgentError(
                    AgentErrorKind.CRASH,
                    f"LangChain agent {type(agent).__name__} has neither 'ainvoke' nor 'invoke'",
                )

        result = await _invoke(method, agent_input)

        if output_extractor is not None:
            return await _apply_output_extractor(
                result, output_extractor, framework="LangChain", default_status=default_status
            )

        mapping = _as_mapping(result)
        if mapping is None:
            return _finalize_result(result, framework="LangChain", default_status=default_status)

        messages = mapping.get("messages")
        last_msg = (
            messages[-1]
            if isinstance(messages, Sequence)
            and not isinstance(messages, (str, bytes))
            and messages
            else None
        )
        text = (
            _extract_text(mapping.get("output"))
            or _extract_text(mapping.get("answer"))
            or _extract_text(last_msg)
        )
        sql = mapping.get("sql")
        if not isinstance(sql, str) or not sql.strip():
            sql = _extract_sql_from_steps(mapping.get("intermediate_steps"), query_tools)
        if (not isinstance(sql, str) or not sql.strip()) and messages is not None:
            sql = _extract_sql_from_messages(messages, query_tools)
        rows, cols = _coerce_rows(mapping.get("rows"), mapping.get("columns"))
        tool_calls = (
            mapping.get("tool_calls")
            or _extract_tool_calls_from_steps(mapping.get("intermediate_steps"))
            or _extract_tool_calls_from_messages(messages)
        )

        payload: dict[str, Any] = {
            "answer": text,
            "sql": sql,
            "rows": rows,
            "columns": cols,
            "status": mapping.get("status"),
            "reason": mapping.get("reason"),
            "truncated": mapping.get("truncated"),
            "tool_calls": tool_calls,
        }
        return _finalize_result(payload, framework="LangChain", default_status=default_status)

    return answer


async def _run_llamaindex_workflow(
    workflow: Any,
    *,
    question: str,
    history: list[dict[str, str]],
    session_id: str,
    params: dict[str, Any],
    start_event_factory: Callable[..., Any] | None,
    default_status: Behavior | str | None,
    input_builder: InputBuilder | None,
    output_extractor: OutputExtractor | None,
) -> dict[str, Any]:
    run_method = getattr(workflow, "run", None)
    if run_method is None:
        raise AgentError(
            AgentErrorKind.CRASH,
            f"LlamaIndex workflow {type(workflow).__name__} has no 'run' method",
        )
    if start_event_factory is not None:
        event = await _call_hook(
            start_event_factory,
            question=question,
            history=history,
            session_id=session_id,
            params=params,
        )
        raw_result = await _invoke_on_loop(run_method, start_event=event)
    elif input_builder is not None:
        built = await _call_hook(
            input_builder,
            question=question,
            history=history,
            session_id=session_id,
            params=params,
        )
        if isinstance(built, Mapping):
            raw_result = await _invoke_on_loop(run_method, **built)
        else:
            raw_result = await _invoke_on_loop(run_method, start_event=built)
    else:
        raw_result = await _invoke_on_loop(
            run_method,
            question=question,
            history=history,
            messages=_format_messages(history, question),
            **params,
        )

    if output_extractor is not None:
        return await _apply_output_extractor(
            raw_result, output_extractor, framework="LlamaIndex", default_status=default_status
        )

    # Handle StopEvent-like objects exposing `.result`
    if hasattr(raw_result, "result") and not isinstance(raw_result, Mapping):
        inner = raw_result.result
        if inner is not None:
            raw_result = inner

    mapping = _as_mapping(raw_result)
    if mapping is None:
        return _finalize_result(raw_result, framework="LlamaIndex", default_status=default_status)

    rows, cols = _coerce_rows(mapping.get("rows"), mapping.get("columns"))
    payload: dict[str, Any] = {
        "answer": _extract_text(mapping),
        "sql": mapping.get("sql") or mapping.get("sql_query"),
        "rows": rows,
        "columns": cols,
        "status": mapping.get("status"),
        "reason": mapping.get("reason"),
        "truncated": mapping.get("truncated"),
        "tool_calls": mapping.get("tool_calls"),
    }
    return _finalize_result(payload, framework="LlamaIndex", default_status=default_status)


async def _run_llamaindex_engine(
    engine: Any,
    *,
    question: str,
    history: list[dict[str, str]],
    session_id: str,
    params: dict[str, Any],
    sql_metadata_keys: tuple[str, ...],
    rows_metadata_keys: tuple[str, ...],
    default_status: Behavior | str | None,
    input_builder: InputBuilder | None,
    output_extractor: OutputExtractor | None,
) -> dict[str, Any]:
    if input_builder is not None:
        query_arg = await _call_hook(
            input_builder,
            question=question,
            history=history,
            session_id=session_id,
            params=params,
        )
    else:
        query_arg = _format_history_text(history, question) if history else question

    method = getattr(engine, "aquery", None) or getattr(engine, "query", None)
    if method is None:
        raise AgentError(
            AgentErrorKind.CRASH,
            f"LlamaIndex engine {type(engine).__name__} has neither 'aquery' nor 'query'",
        )
    response = await _invoke(method, query_arg)

    if output_extractor is not None:
        return await _apply_output_extractor(
            response, output_extractor, framework="LlamaIndex", default_status=default_status
        )

    if response is None:
        raise AgentError(AgentErrorKind.INVALID_RESPONSE, "LlamaIndex query engine returned None")
    if isinstance(response, (str, Mapping)):
        return _finalize_result(response, framework="LlamaIndex", default_status=default_status)

    text = getattr(response, "response", None)
    if text is None:
        text = str(response)
    metadata = getattr(response, "metadata", None)
    sql: str | None = None
    rows: list[Any] | None = None
    cols: list[str] | None = None
    if isinstance(metadata, Mapping):
        for key in sql_metadata_keys:
            val = metadata.get(key)
            if isinstance(val, str) and val.strip():
                sql = val.strip()
                break
        for key in rows_metadata_keys:
            candidate_rows, candidate_cols = _coerce_rows(
                metadata.get(key), metadata.get("columns")
            )
            if candidate_rows is not None and candidate_rows:
                rows, cols = candidate_rows, candidate_cols
                break

    payload: dict[str, Any] = {
        "answer": str(text) if text is not None else None,
        "sql": sql,
        "rows": rows,
        "columns": cols,
    }
    return _finalize_result(payload, framework="LlamaIndex", default_status=default_status)


def llamaindex_adapter(
    engine_or_workflow: Any,
    *,
    is_workflow: bool | None = None,
    start_event_factory: Callable[..., Any] | None = None,
    sql_metadata_keys: tuple[str, ...] = ("sql_query", "sql"),
    rows_metadata_keys: tuple[str, ...] = ("rows", "result"),
    default_status: Behavior | str | None = Behavior.ANSWER,
    input_builder: InputBuilder | None = None,
    output_extractor: OutputExtractor | None = None,
) -> AdapterCallable:
    """Wrap a LlamaIndex ``NLSQLTableQueryEngine`` or ``Workflow`` for MindzEval.

    For query engines, extracts ``str(response)`` and ``response.metadata['sql_query']``.
    For workflows, awaits ``workflow.run(...)`` and normalizes dict/event outputs.
    """
    use_workflow = (
        is_workflow
        if is_workflow is not None
        else (
            hasattr(engine_or_workflow, "run")
            and not hasattr(engine_or_workflow, "query")
            and not hasattr(engine_or_workflow, "aquery")
        )
    )

    async def answer(
        question: str,
        history: list[dict[str, str]] | None = None,
        session_id: str = "",
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        hist = list(history or [])
        run_params = dict(params or {})
        if use_workflow:
            return await _run_llamaindex_workflow(
                engine_or_workflow,
                question=question,
                history=hist,
                session_id=session_id,
                params=run_params,
                start_event_factory=start_event_factory,
                default_status=default_status,
                input_builder=input_builder,
                output_extractor=output_extractor,
            )
        return await _run_llamaindex_engine(
            engine_or_workflow,
            question=question,
            history=hist,
            session_id=session_id,
            params=run_params,
            sql_metadata_keys=sql_metadata_keys,
            rows_metadata_keys=rows_metadata_keys,
            default_status=default_status,
            input_builder=input_builder,
            output_extractor=output_extractor,
        )

    return answer


def crewai_adapter(
    crew: Any,
    *,
    question_key: str = "question",
    history_key: str | None = "history",
    default_status: Behavior | str | None = None,
    input_builder: InputBuilder | None = None,
    output_extractor: OutputExtractor | None = None,
) -> AdapterCallable:
    """Wrap a CrewAI ``Crew`` instance or crew factory callable for MindzEval.

    Calls ``kickoff_async`` / ``kickoff`` and extracts structured fields from
    ``json_dict``, ``pydantic.model_dump()``, or ``raw`` text. Passing a factory
    ``build_crew`` (accepting zero args or ``params``) creates a fresh crew per turn.
    """

    async def answer(
        question: str,
        history: list[dict[str, str]] | None = None,
        session_id: str = "",
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        hist = list(history or [])
        run_params = dict(params or {})

        if callable(crew) and not hasattr(crew, "kickoff") and not hasattr(crew, "kickoff_async"):
            crew_obj = (
                await _invoke(crew, run_params)
                if _callable_accepts(crew, "params")
                else await _invoke(crew)
            )
        else:
            crew_obj = crew

        if input_builder is not None:
            kickoff_inputs = await _call_hook(
                input_builder,
                question=question,
                history=hist,
                session_id=session_id,
                params=run_params,
            )
        else:
            kickoff_inputs = {question_key: question}
            if history_key is not None:
                history_lines = "\n".join(
                    f"{m.get('role', 'user')}: {m.get('content', '')}" for m in hist
                )
                kickoff_inputs[history_key] = history_lines or "(no prior turns)"

        method = getattr(crew_obj, "kickoff_async", None) or getattr(crew_obj, "kickoff", None)
        if method is None:
            raise AgentError(
                AgentErrorKind.CRASH,
                f"CrewAI object {type(crew_obj).__name__} has neither 'kickoff_async' nor 'kickoff'",
            )

        if _callable_accepts(method, "inputs"):
            output = await _invoke(method, inputs=kickoff_inputs)
        else:
            output = await _invoke(method, kickoff_inputs)

        if output_extractor is not None:
            return await _apply_output_extractor(
                output, output_extractor, framework="CrewAI", default_status=default_status
            )

        if output is None:
            raise AgentError(AgentErrorKind.INVALID_RESPONSE, "CrewAI crew returned None")
        if isinstance(output, (str, Mapping)):
            return _finalize_result(output, framework="CrewAI", default_status=default_status)

        structured: Mapping[str, Any] = {}
        json_dict = getattr(output, "json_dict", None)
        if isinstance(json_dict, Mapping):
            structured = json_dict
        else:
            pydantic_obj = getattr(output, "pydantic", None)
            if pydantic_obj is not None:
                dumped = _as_mapping(pydantic_obj)
                if dumped is not None:
                    structured = dumped

        raw_text = getattr(output, "raw", None)
        answer_text = structured.get("answer") if structured.get("answer") is not None else raw_text
        if answer_text is None and hasattr(output, "to_dict"):
            dumped = _as_mapping(output)
            if dumped is not None:
                structured = dumped
                answer_text = structured.get("answer") or structured.get("raw")

        rows, cols = _coerce_rows(structured.get("rows"), structured.get("columns"))
        payload: dict[str, Any] = {
            "answer": answer_text,
            "sql": structured.get("sql"),
            "rows": rows,
            "columns": cols,
            "status": structured.get("status"),
            "reason": structured.get("reason"),
            "truncated": structured.get("truncated"),
            "tool_calls": structured.get("tool_calls"),
        }
        return _finalize_result(payload, framework="CrewAI", default_status=default_status)

    return answer


def _extract_sql_list_from_tool_calls(
    tool_calls: Sequence[Mapping[str, Any]] | None,
    sql_tools: tuple[str, ...],
) -> tuple[str | None, list[str] | None]:
    if not tool_calls:
        return None, None
    sqls: list[str] = []
    for tc in tool_calls:
        name = tc.get("name")
        if name in sql_tools or not sql_tools:
            cand = _parse_sql_from_tool_input(tc.get("arguments"))
            if cand:
                sqls.append(cand)
    if not sqls:
        return None, None
    return sqls[-1], (sqls if len(sqls) > 1 else None)


def openai_agents_adapter(
    runner_or_callable: Any,
    *,
    sql_tools: Sequence[str] = _DEFAULT_SQL_TOOLS,
    input_builder: InputBuilder | None = None,
    output_extractor: OutputExtractor | None = None,
    default_status: Behavior | str | None = None,
) -> AdapterCallable:
    """Wrap an OpenAI Agents SDK runner callable (or ``Runner.run``) for MindzEval."""
    tool_names = tuple(sql_tools)

    async def answer(
        question: str,
        history: list[dict[str, str]] | None = None,
        session_id: str = "",
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        hist = list(history or [])
        run_params = dict(params or {})
        payload_in = (
            await _call_hook(
                input_builder,
                question=question,
                history=hist,
                session_id=session_id,
                params=run_params,
            )
            if input_builder is not None
            else question
        )
        output = await _invoke(runner_or_callable, payload_in)
        if output_extractor is not None:
            return await _apply_output_extractor(
                output,
                output_extractor,
                framework="OpenAI Agents SDK",
                default_status=default_status,
            )
        if isinstance(output, (str, Mapping)):
            return _finalize_result(
                output, framework="OpenAI Agents SDK", default_status=default_status
            )

        tool_calls: list[dict[str, Any]] = []
        for item in getattr(output, "new_items", ()) or ():
            raw_item = getattr(item, "raw_item", item)
            t_name = getattr(raw_item, "name", None) or getattr(item, "name", None)
            if not isinstance(t_name, str):
                continue
            args = getattr(raw_item, "arguments", None) or getattr(item, "arguments", None)
            out_val = getattr(item, "output", None)
            tool_calls.append(
                {"name": t_name, "arguments": _normalize_tool_args(args), "output": out_val}
            )
        last_sql, sql_hist = _extract_sql_list_from_tool_calls(tool_calls, tool_names)
        final = getattr(output, "final_output", None)
        answer_text = _extract_text(final) if final is not None else _extract_text(output)
        payload: dict[str, Any] = {
            "answer": answer_text,
            "sql": last_sql,
            "sql_history": sql_hist,
            "tool_calls": tool_calls or None,
        }
        return _finalize_result(
            payload, framework="OpenAI Agents SDK", default_status=default_status
        )

    return answer


def pydantic_ai_adapter(
    agent: Any,
    *,
    sql_tools: Sequence[str] = _DEFAULT_SQL_TOOLS,
    input_builder: InputBuilder | None = None,
    output_extractor: OutputExtractor | None = None,
    default_status: Behavior | str | None = None,
) -> AdapterCallable:
    """Wrap a PydanticAI ``Agent`` (supporting ``.run()`` / ``.run_sync()``) for MindzEval."""
    tool_names = tuple(sql_tools)

    async def answer(
        question: str,
        history: list[dict[str, str]] | None = None,
        session_id: str = "",
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        hist = list(history or [])
        run_params = dict(params or {})
        user_prompt = (
            await _call_hook(
                input_builder,
                question=question,
                history=hist,
                session_id=session_id,
                params=run_params,
            )
            if input_builder is not None
            else question
        )
        run_fn = (
            agent
            if callable(agent) and not hasattr(agent, "run")
            else (getattr(agent, "run", None) or getattr(agent, "run_sync", None))
        )
        if run_fn is None:
            raise AgentError(
                AgentErrorKind.CRASH,
                f"PydanticAI object {type(agent).__name__} has neither 'run' nor 'run_sync'",
            )
        output = await _invoke(run_fn, user_prompt)
        if output_extractor is not None:
            return await _apply_output_extractor(
                output, output_extractor, framework="PydanticAI", default_status=default_status
            )
        if isinstance(output, (str, Mapping)):
            return _finalize_result(output, framework="PydanticAI", default_status=default_status)

        tool_calls: list[dict[str, Any]] = []
        msgs_fn = getattr(output, "all_messages", None)
        msgs = msgs_fn() if callable(msgs_fn) else getattr(output, "messages", ())
        for msg in msgs or ():
            for part in getattr(msg, "parts", ()) or ():
                t_name = getattr(part, "tool_name", None)
                if isinstance(t_name, str) and t_name:
                    args = getattr(part, "args", None)
                    if callable(args):
                        args = args()
                    tool_calls.append(
                        {"name": t_name, "arguments": _normalize_tool_args(args), "output": None}
                    )
        last_sql, sql_hist = _extract_sql_list_from_tool_calls(tool_calls, tool_names)
        data = getattr(output, "output", None)
        if data is None:
            data = getattr(output, "data", None)
        mapped = _as_mapping(data)
        usage_fn = getattr(output, "usage", None)
        usage_obj = usage_fn() if callable(usage_fn) else None
        usage_dict: dict[str, Any] | None = None
        if usage_obj is not None:
            usage_dict = {
                "input_tokens": getattr(usage_obj, "request_tokens", None),
                "output_tokens": getattr(usage_obj, "response_tokens", None),
                "llm_calls": getattr(usage_obj, "requests", None),
            }
        payload: dict[str, Any] = {
            "answer": mapped.get("answer") if mapped else _extract_text(data or output),
            "sql": (mapped.get("sql") if mapped else None) or last_sql,
            "sql_history": sql_hist,
            "status": mapped.get("status") if mapped else None,
            "tool_calls": tool_calls or None,
            "usage": usage_dict,
        }
        return _finalize_result(payload, framework="PydanticAI", default_status=default_status)

    return answer


def google_adk_adapter(
    runner_or_callable: Any,
    *,
    sql_tools: Sequence[str] = _DEFAULT_SQL_TOOLS,
    input_builder: InputBuilder | None = None,
    output_extractor: OutputExtractor | None = None,
    default_status: Behavior | str | None = None,
) -> AdapterCallable:
    """Wrap a Google ADK runner / event-stream callable for MindzEval."""
    tool_names = tuple(sql_tools)

    async def answer(
        question: str,
        history: list[dict[str, str]] | None = None,
        session_id: str = "",
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        hist = list(history or [])
        run_params = dict(params or {})
        payload_in = (
            await _call_hook(
                input_builder,
                question=question,
                history=hist,
                session_id=session_id,
                params=run_params,
            )
            if input_builder is not None
            else question
        )
        run_fn = (
            getattr(runner_or_callable, "run_async", None)
            or getattr(runner_or_callable, "run", None)
            or runner_or_callable
        )
        raw_out = await _invoke(run_fn, payload_in)
        if inspect.isasyncgen(raw_out):
            events = [ev async for ev in raw_out]
        elif hasattr(raw_out, "__iter__") and not isinstance(raw_out, (str, bytes, Mapping)):
            events = list(raw_out)
        else:
            events = [raw_out]

        if output_extractor is not None:
            return await _apply_output_extractor(
                events[-1] if len(events) == 1 else events,
                output_extractor,
                framework="Google ADK",
                default_status=default_status,
            )

        tool_calls: list[dict[str, Any]] = []
        texts: list[str] = []
        for ev in events:
            if isinstance(ev, (str, Mapping)):
                t = _extract_text(ev)
                if t:
                    texts.append(t)
                continue
            fc_fn = getattr(ev, "get_function_calls", None)
            if callable(fc_fn):
                for fc in fc_fn() or ():
                    fname = getattr(fc, "name", None)
                    if isinstance(fname, str):
                        tool_calls.append(
                            {
                                "name": fname,
                                "arguments": _normalize_tool_args(getattr(fc, "args", None)),
                                "output": None,
                            }
                        )
            t = _extract_text(getattr(ev, "content", ev))
            if t:
                texts.append(t)
        last_sql, sql_hist = _extract_sql_list_from_tool_calls(tool_calls, tool_names)
        payload: dict[str, Any] = {
            "answer": texts[-1] if texts else None,
            "sql": last_sql,
            "sql_history": sql_hist,
            "tool_calls": tool_calls or None,
        }
        return _finalize_result(payload, framework="Google ADK", default_status=default_status)

    return answer


def cortex_analyst_adapter(
    analyst_callable: Any,
    *,
    input_builder: InputBuilder | None = None,
    output_extractor: OutputExtractor | None = None,
    default_status: Behavior | str | None = None,
) -> AdapterCallable:
    """Wrap a Snowflake Cortex Analyst client/callable, normalizing content blocks and SQL."""

    async def answer(
        question: str,
        history: list[dict[str, str]] | None = None,
        session_id: str = "",
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        hist = list(history or [])
        run_params = dict(params or {})
        payload_in = (
            await _call_hook(
                input_builder,
                question=question,
                history=hist,
                session_id=session_id,
                params=run_params,
            )
            if input_builder is not None
            else {"question": question, "history": hist}
        )
        output = await _invoke(analyst_callable, payload_in)
        if output_extractor is not None:
            return await _apply_output_extractor(
                output,
                output_extractor,
                framework="Cortex Analyst",
                default_status=default_status,
            )
        mapped = _as_mapping(output) or {}
        message = mapped.get("message") if isinstance(mapped.get("message"), Mapping) else mapped
        blocks = message.get("content") if isinstance(message, Mapping) else None
        texts: list[str] = []
        sql_stmt: str | None = mapped.get("sql") if isinstance(mapped.get("sql"), str) else None
        if isinstance(blocks, Sequence) and not isinstance(blocks, (str, bytes)):
            for blk in blocks:
                if not isinstance(blk, Mapping):
                    continue
                if isinstance(blk.get("text"), str):
                    texts.append(blk["text"])
                if blk.get("type") == "sql" and isinstance(blk.get("statement"), str):
                    sql_stmt = blk["statement"]
        rows, cols = _coerce_rows(mapped.get("rows"), mapped.get("columns"))
        payload: dict[str, Any] = {
            "answer": "\n".join(texts).strip() or mapped.get("answer") or _extract_text(output),
            "sql": sql_stmt,
            "rows": rows,
            "columns": cols,
            "status": mapped.get("status"),
            "semantic_query": mapped.get("semantic_query"),
        }
        return _finalize_result(payload, framework="Cortex Analyst", default_status=default_status)

    return answer


def databricks_genie_adapter(
    genie_callable: Any,
    *,
    input_builder: InputBuilder | None = None,
    output_extractor: OutputExtractor | None = None,
    default_status: Behavior | str | None = None,
) -> AdapterCallable:
    """Wrap a Databricks AI/BI Genie conversation callable, extracting query & attachments."""

    async def answer(
        question: str,
        history: list[dict[str, str]] | None = None,
        session_id: str = "",
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        hist = list(history or [])
        run_params = dict(params or {})
        payload_in = (
            await _call_hook(
                input_builder,
                question=question,
                history=hist,
                session_id=session_id,
                params=run_params,
            )
            if input_builder is not None
            else question
        )
        output = await _invoke(genie_callable, payload_in)
        if output_extractor is not None:
            return await _apply_output_extractor(
                output,
                output_extractor,
                framework="Databricks Genie",
                default_status=default_status,
            )
        mapped = _as_mapping(output) or {}
        sql_stmt: str | None = mapped.get("sql") if isinstance(mapped.get("sql"), str) else None
        texts: list[str] = []
        attachments = mapped.get("attachments") or getattr(output, "attachments", None) or ()
        for att in attachments:
            att_m = _as_mapping(att) or {}
            txt = att_m.get("text")
            if isinstance(txt, Mapping) and isinstance(txt.get("content"), str):
                texts.append(txt["content"])
            elif isinstance(txt, str):
                texts.append(txt)
            q_blk = att_m.get("query")
            if isinstance(q_blk, Mapping) and isinstance(q_blk.get("query"), str):
                sql_stmt = q_blk["query"]
        rows, cols = _coerce_rows(mapped.get("rows"), mapped.get("columns"))
        payload: dict[str, Any] = {
            "answer": "\n".join(texts).strip() or mapped.get("answer") or _extract_text(output),
            "sql": sql_stmt,
            "rows": rows,
            "columns": cols,
            "status": mapped.get("status"),
        }
        return _finalize_result(
            payload, framework="Databricks Genie", default_status=default_status
        )

    return answer


def dbt_semantic_adapter(
    semantic_callable: Any,
    *,
    input_builder: InputBuilder | None = None,
    output_extractor: OutputExtractor | None = None,
    default_status: Behavior | str | None = None,
) -> AdapterCallable:
    """Wrap a semantic-layer callable (dbt MetricFlow / Cube) preserving ``semantic_query``."""

    async def answer(
        question: str,
        history: list[dict[str, str]] | None = None,
        session_id: str = "",
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        hist = list(history or [])
        run_params = dict(params or {})
        payload_in = (
            await _call_hook(
                input_builder,
                question=question,
                history=hist,
                session_id=session_id,
                params=run_params,
            )
            if input_builder is not None
            else question
        )
        output = await _invoke(semantic_callable, payload_in)
        if output_extractor is not None:
            return await _apply_output_extractor(
                output,
                output_extractor,
                framework="Semantic Layer",
                default_status=default_status,
            )
        mapped = _as_mapping(output) or {}
        sem = mapped.get("semantic_query") or {
            k: mapped[k]
            for k in ("metrics", "dimensions", "filters")
            if k in mapped and mapped[k] is not None
        }
        raw_rows = mapped.get("rows") if "rows" in mapped else mapped.get("data")
        rows, cols = _coerce_rows(raw_rows, mapped.get("columns"))
        payload: dict[str, Any] = {
            "answer": mapped.get("answer") or _extract_text(output),
            "sql": mapped.get("sql") or mapped.get("compiled_sql"),
            "rows": rows,
            "columns": cols,
            "semantic_query": sem or None,
            "status": mapped.get("status"),
        }
        return _finalize_result(payload, framework="Semantic Layer", default_status=default_status)

    return answer


cube_adapter = dbt_semantic_adapter


__all__ = [
    "cortex_analyst_adapter",
    "crewai_adapter",
    "cube_adapter",
    "databricks_genie_adapter",
    "dbt_semantic_adapter",
    "google_adk_adapter",
    "langchain_sql_adapter",
    "langgraph_adapter",
    "llamaindex_adapter",
    "openai_agents_adapter",
    "pydantic_ai_adapter",
]
