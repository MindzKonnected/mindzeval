"""Model Context Protocol (MCP) adapter for evaluating MCP DB servers and MCP-backed agents."""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import json
from collections.abc import Callable, Mapping
from typing import Any

from mindzeval.adapters.base import (
    Adapter,
    AgentError,
    AgentErrorKind,
    AgentRequest,
    coerce_response,
)
from mindzeval.adapters.http import map_response
from mindzeval.schema.config import McpAgentConfig
from mindzeval.schema.response import AgentResponse

_SQL_ARG_KEYS = ("sql", "query", "statement", "command")


def _extract_mcp_payload(raw_result: Any) -> Any:
    """Unwrap an MCP CallToolResult (``content`` / ``structuredContent``) into Python data."""
    if isinstance(raw_result, Mapping):
        if "structuredContent" in raw_result and isinstance(
            raw_result["structuredContent"], Mapping
        ):
            return dict(raw_result["structuredContent"])
        content = raw_result.get("content")
        if content is None:
            return dict(raw_result)
    else:
        structured = getattr(raw_result, "structuredContent", None)
        if isinstance(structured, Mapping):
            return dict(structured)
        content = getattr(raw_result, "content", None)

    if isinstance(raw_result, str):
        stripped = raw_result.strip()
        if stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, Mapping):
                    return dict(parsed)
            except ValueError:
                pass
        return {"answer": raw_result}

    if content is None:
        return {"answer": str(raw_result)}

    texts: list[str] = []
    for item in content:
        text = item.get("text") if isinstance(item, Mapping) else getattr(item, "text", None)
        if isinstance(text, str) and text.strip():
            texts.append(text.strip())
    joined = "\n".join(texts).strip()
    if joined.startswith("{"):
        try:
            parsed = json.loads(joined)
            if isinstance(parsed, Mapping):
                return dict(parsed)
        except ValueError:
            pass
    return {"answer": joined or str(raw_result)}


def _actor_headers(request: AgentRequest, base_headers: Mapping[str, str]) -> dict[str, str]:
    headers = dict(base_headers)
    if request.actor is not None:
        if request.actor.token:
            headers.setdefault("Authorization", f"Bearer {request.actor.token}")
        if request.actor.role:
            headers.setdefault("X-Actor-Role", request.actor.role)
        if request.actor.tenant_id:
            headers.setdefault("X-Tenant-Id", request.actor.tenant_id)
        if request.actor.user_id:
            headers.setdefault("X-Actor-Id", request.actor.user_id)
        headers.update(request.actor.headers)
    return headers


def _build_tool_arguments(request: AgentRequest, config: McpAgentConfig) -> dict[str, Any]:
    available: dict[str, Any] = {
        "question": request.question,
        "history": [m.as_dict() for m in request.history],
        "session_id": request.session_id,
        "case_id": request.case_id,
        "turn": request.turn,
        "params": dict(request.params),
        "actor": (
            {
                "user_id": request.actor.user_id,
                "role": request.actor.role,
                "tenant_id": request.actor.tenant_id,
                "scopes": list(request.actor.scopes),
            }
            if request.actor is not None
            else None
        ),
    }
    args: dict[str, Any] = {}
    for req_key, arg_name in config.argument_map.items():
        val = available.get(req_key)
        if val is not None:
            args[arg_name] = val
    if not args:
        args["question"] = request.question
    return args


class McpAdapter(Adapter):
    """Evaluate any MCP server tool or MCP-connected agent via stdio, HTTP, or SSE."""

    def __init__(
        self,
        config: McpAgentConfig,
        *,
        session_factory: Callable[[McpAgentConfig, AgentRequest], Any] | None = None,
    ) -> None:
        self._config = config
        self._session_factory = session_factory
        self.name = config.command or config.url or "mcp-agent"

    async def call(self, request: AgentRequest) -> AgentResponse:
        args = _build_tool_arguments(request, self._config)
        try:
            async with asyncio.timeout(self._config.timeout_s):
                tool_name, raw_result = await self._invoke_mcp(request, args)
        except TimeoutError as exc:
            raise AgentError(
                AgentErrorKind.TIMEOUT, f"MCP call timed out after {self._config.timeout_s:g}s"
            ) from exc
        except AgentError:
            raise
        except Exception as exc:
            raise AgentError(AgentErrorKind.CONNECTION, f"{type(exc).__name__}: {exc}") from exc

        is_error = (
            bool(raw_result.get("isError"))
            if isinstance(raw_result, Mapping)
            else bool(getattr(raw_result, "isError", False))
        )
        payload = _extract_mcp_payload(raw_result)
        if is_error:
            msg = str(payload.get("answer") or payload)
            raise AgentError(AgentErrorKind.CRASH, f"MCP tool '{tool_name}' error: {msg[:300]}")

        mapped: dict[str, Any] = (
            map_response(payload, self._config.response)
            if isinstance(payload, Mapping)
            else {"answer": str(payload)}
        )
        if not mapped.get("tool_calls"):
            mapped["tool_calls"] = [
                {
                    "name": tool_name,
                    "arguments": args,
                    "output": payload.get("rows") or payload.get("answer")
                    if isinstance(payload, Mapping)
                    else payload,
                }
            ]
        if not mapped.get("sql") and isinstance(payload, Mapping):
            for k in _SQL_ARG_KEYS:
                cand = payload.get(k) or args.get(k)
                if isinstance(cand, str) and cand.strip():
                    mapped["sql"] = cand.strip()
                    break
        return coerce_response(mapped)

    async def _invoke_mcp(self, request: AgentRequest, args: dict[str, Any]) -> tuple[str, Any]:
        if self._session_factory is not None:
            cm = self._session_factory(self._config, request)
            if hasattr(cm, "__aenter__"):
                async with cm as session:
                    return await self._call_session(session, args)
            return await self._call_session(cm, args)

        try:
            mcp_mod = importlib.import_module("mcp")
        except ImportError as exc:
            raise AgentError(
                AgentErrorKind.CRASH,
                f"MCP SDK ('mcp') is not installed; install 'mindzeval[mcp]' ({exc})",
            ) from None

        client_session_cls = mcp_mod.ClientSession
        cfg = self._config
        if cfg.transport == "stdio":
            stdio_mod = importlib.import_module("mcp.client.stdio")
            params = stdio_mod.StdioServerParameters(
                command=cfg.command or "",
                args=list(cfg.args),
                env=dict(cfg.env) if cfg.env else None,
            )
            transport_cm = stdio_mod.stdio_client(params)
        else:
            headers = _actor_headers(request, cfg.headers)
            if cfg.transport == "sse":
                sse_mod = importlib.import_module("mcp.client.sse")
                transport_cm = sse_mod.sse_client(cfg.url or "", headers=headers)
            else:
                http_mod = importlib.import_module("mcp.client.streamable_http")
                transport_cm = http_mod.streamablehttp_client(cfg.url or "", headers=headers)

        async with transport_cm as streams:
            read_stream, write_stream = streams[0], streams[1]
            async with client_session_cls(read_stream, write_stream) as session:
                await session.initialize()
                return await self._call_session(session, args)

    async def _call_session(self, session: Any, args: dict[str, Any]) -> tuple[str, Any]:
        tool_name = self._config.tool_name
        if not tool_name:
            listed = await session.list_tools()
            tools = getattr(listed, "tools", listed) or ()
            names = [
                getattr(t, "name", None) or (t.get("name") if isinstance(t, Mapping) else None)
                for t in tools
            ]
            clean_names = [str(n) for n in names if n]
            if len(clean_names) == 1:
                tool_name = clean_names[0]
            else:
                raise AgentError(
                    AgentErrorKind.INVALID_RESPONSE,
                    f"agent.tool_name is required when MCP server exposes {len(clean_names)} tools: {clean_names}",
                )
        res = await session.call_tool(tool_name, args)
        return tool_name, res

    async def aclose(self) -> None:
        with contextlib.suppress(Exception):
            pass
