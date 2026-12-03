"""Pluggable AI-judge providers: OpenAI, Google Gemini, Perplexity, OpenAI-compatible, and custom."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

from mindzeval.adapters.python import load_target
from mindzeval.errors import ConfigError, Issue
from mindzeval.judge.base import (
    JudgeCompletion,
    JudgeError,
    JudgeErrorKind,
    JudgeMessage,
    JudgeModel,
    JudgeUsage,
    ResilientJudge,
    parse_json_object,
)
from mindzeval.schema.config import JudgeConfig, JudgeMetricConfig


@dataclass(frozen=True)
class ProviderSpec:
    """Declarative configuration for an OpenAI-compatible chat completions provider."""

    name: str
    default_base_url: str | None
    env_vars: tuple[str, ...] = ()
    schema_style: str = "openai"  # "openai" | "perplexity" | "json_object"
    requires_api_key: bool = True
    requires_base_url: bool = False


_OPENAI_COMPATIBLE_SPECS: dict[str, ProviderSpec] = {
    "openai": ProviderSpec(
        name="openai",
        default_base_url="https://api.openai.com/v1/chat/completions",
        env_vars=("OPENAI_API_KEY",),
        schema_style="openai",
        requires_api_key=True,
    ),
    "perplexity": ProviderSpec(
        name="perplexity",
        default_base_url="https://api.perplexity.ai/chat/completions",
        env_vars=("PERPLEXITY_API_KEY", "PPLX_API_KEY"),
        schema_style="perplexity",
        requires_api_key=True,
    ),
    "openai_compatible": ProviderSpec(
        name="openai_compatible",
        default_base_url=None,
        env_vars=("OPENAI_API_KEY",),
        schema_style="json_object",
        requires_api_key=False,
        requires_base_url=True,
    ),
}


def _resolve_api_key(
    explicit: str | None,
    env_vars: tuple[str, ...],
    environ: Mapping[str, str],
) -> str | None:
    if explicit:
        return explicit
    for var in env_vars:
        val = environ.get(var, "").strip()
        if val:
            return val
    return None


def _raise_http_status_error(provider: str, response: httpx.Response) -> None:
    status = response.status_code
    reason = response.reason_phrase or "error"
    detail = ""
    try:
        err_json = response.json()
        if isinstance(err_json, dict):
            err_obj = err_json.get("error")
            if isinstance(err_obj, dict) and err_obj.get("message"):
                detail = str(err_obj["message"])[:200]
            elif isinstance(err_obj, str):
                detail = err_obj[:200]
    except (json.JSONDecodeError, ValueError):
        detail = ""

    suffix = f": {detail}" if detail else ""
    msg = f"judge '{provider}' returned HTTP {status} ({reason}){suffix}"

    if status == 429:
        raise JudgeError(JudgeErrorKind.RATE_LIMITED, msg)
    if status in (401, 403):
        raise JudgeError(JudgeErrorKind.AUTH, msg)
    if status >= 500:
        raise JudgeError(JudgeErrorKind.CRASH, msg, retryable=True)
    raise JudgeError(JudgeErrorKind.BAD_REQUEST, msg)


class OpenAICompatibleProvider(JudgeModel):
    """Shared async HTTP provider for OpenAI, Perplexity, and any OpenAI-compatible endpoint."""

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        endpoint: str,
        api_key: str | None = None,
        schema_style: str = "openai",
        temperature: float | None = 0.0,
        max_tokens: int | None = None,
        headers: Mapping[str, str] | None = None,
        params: Mapping[str, Any] | None = None,
        timeout_s: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self._endpoint = endpoint
        self._api_key = api_key
        self._schema_style = schema_style
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._headers = dict(headers or {})
        self._params = dict(params or {})
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout_s, follow_redirects=False)

    async def generate(
        self,
        messages: Sequence[JudgeMessage],
        *,
        json_schema: dict[str, Any] | None = None,
        schema_name: str = "judge_evaluation",
    ) -> JudgeCompletion:
        body: dict[str, Any] = {
            **self._params,
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
        }
        if self._temperature is not None:
            body.setdefault("temperature", self._temperature)
        if self._max_tokens is not None:
            body.setdefault("max_tokens", self._max_tokens)

        if json_schema is not None and "response_format" not in body:
            if self._schema_style == "openai":
                safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", schema_name)[:64] or "judge_evaluation"
                body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": safe_name,
                        "strict": True,
                        "schema": json_schema,
                    },
                }
            elif self._schema_style == "perplexity":
                body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"schema": json_schema},
                }
            else:
                body["response_format"] = {"type": "json_object"}

        headers: dict[str, str] = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            **self._headers,
        }
        if self._api_key and "authorization" not in {k.lower() for k in headers}:
            headers["Authorization"] = f"Bearer {self._api_key}"

        started = time.perf_counter()
        try:
            response = await self._client.post(self._endpoint, json=body, headers=headers)
        except httpx.TimeoutException as exc:
            raise JudgeError(
                JudgeErrorKind.TIMEOUT, f"judge '{self.provider}' request timed out"
            ) from exc
        except httpx.HTTPError as exc:
            raise JudgeError(
                JudgeErrorKind.CONNECTION,
                f"judge '{self.provider}' connection error: {type(exc).__name__}: {exc}",
            ) from exc
        latency_ms = (time.perf_counter() - started) * 1000

        if response.status_code >= 400:
            _raise_http_status_error(self.provider, response)

        try:
            payload = response.json()
        except (json.JSONDecodeError, ValueError):
            raise JudgeError(
                JudgeErrorKind.INVALID_RESPONSE,
                f"judge '{self.provider}' returned non-JSON response",
            ) from None

        text = _extract_openai_text(payload, self.provider)
        usage = _extract_openai_usage(payload)
        parsed = parse_json_object(text) if json_schema is not None else None
        return JudgeCompletion(text=text, parsed=parsed, usage=usage, latency_ms=latency_ms)

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


def _extract_openai_text(payload: Any, provider: str) -> str:
    if not isinstance(payload, dict):
        raise JudgeError(
            JudgeErrorKind.INVALID_RESPONSE, f"judge '{provider}' payload is not an object"
        )
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise JudgeError(
            JudgeErrorKind.INVALID_RESPONSE, f"judge '{provider}' response has no choices"
        )
    first = choices[0]
    message = first.get("message") if isinstance(first, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            str(item.get("text", ""))
            for item in content
            if isinstance(item, dict) and item.get("type") in ("text", "output_text")
        ]
        joined = "".join(parts).strip()
        if joined:
            return joined
    raise JudgeError(
        JudgeErrorKind.INVALID_RESPONSE, f"judge '{provider}' choice has no text content"
    )


def _extract_openai_usage(payload: dict[str, Any]) -> JudgeUsage:
    raw = payload.get("usage")
    if not isinstance(raw, dict):
        return JudgeUsage(llm_calls=1)
    cost = raw.get("cost")
    cost_usd: float | None = None
    if isinstance(cost, dict) and isinstance(cost.get("total_cost"), (int, float)):
        cost_usd = float(cost["total_cost"])
    elif isinstance(cost, (int, float)):
        cost_usd = float(cost)
    in_tok = raw.get("prompt_tokens")
    out_tok = raw.get("completion_tokens")
    return JudgeUsage(
        input_tokens=int(in_tok) if isinstance(in_tok, int) else None,
        output_tokens=int(out_tok) if isinstance(out_tok, int) else None,
        llm_calls=1,
        cost_usd=cost_usd,
    )


def _sanitize_gemini_schema(schema: Any) -> Any:
    """Adapt JSON Schema to Gemini's OpenAPI-style responseSchema subset."""
    if isinstance(schema, dict):
        cleaned: dict[str, Any] = {}
        for k, v in schema.items():
            if k in ("additionalProperties", "$schema", "title", "default"):
                continue
            if k == "type" and isinstance(v, list):
                non_null = [t for t in v if t != "null"]
                cleaned["type"] = non_null[0] if non_null else "string"
                if "null" in v:
                    cleaned["nullable"] = True
            else:
                cleaned[k] = _sanitize_gemini_schema(v)
        return cleaned
    if isinstance(schema, list):
        return [_sanitize_gemini_schema(item) for item in schema]
    return schema


class GoogleGeminiProvider(JudgeModel):
    """Google Gemini REST provider (``generativelanguage.googleapis.com/v1beta``)."""

    DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
    ENV_VARS = ("GEMINI_API_KEY", "GOOGLE_API_KEY")

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str | None = None,
        temperature: float | None = 0.0,
        max_tokens: int | None = None,
        headers: Mapping[str, str] | None = None,
        params: Mapping[str, Any] | None = None,
        timeout_s: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.provider = "google"
        self.model = model
        self._api_key = api_key
        base = (base_url or self.DEFAULT_BASE_URL).rstrip("/")
        model_id = model.removeprefix("models/")
        self._endpoint = f"{base}/models/{quote(model_id, safe='')}:generateContent"
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._headers = dict(headers or {})
        self._params = dict(params or {})
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout_s, follow_redirects=False)

    async def generate(
        self,
        messages: Sequence[JudgeMessage],
        *,
        json_schema: dict[str, Any] | None = None,
        schema_name: str = "judge_evaluation",
    ) -> JudgeCompletion:
        del schema_name
        system_parts: list[dict[str, str]] = []
        contents: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "system":
                system_parts.append({"text": m.content})
            else:
                role = "model" if m.role == "assistant" else "user"
                contents.append({"role": role, "parts": [{"text": m.content}]})

        gen_config: dict[str, Any] = dict(self._params.get("generationConfig", {}))
        if self._temperature is not None:
            gen_config.setdefault("temperature", self._temperature)
        if self._max_tokens is not None:
            gen_config.setdefault("maxOutputTokens", self._max_tokens)
        if json_schema is not None:
            gen_config.setdefault("responseMimeType", "application/json")
            gen_config.setdefault("responseSchema", _sanitize_gemini_schema(json_schema))

        body: dict[str, Any] = {
            **{k: v for k, v in self._params.items() if k != "generationConfig"},
            "contents": contents,
        }
        if system_parts:
            body["systemInstruction"] = {"parts": system_parts}
        if gen_config:
            body["generationConfig"] = gen_config

        headers: dict[str, str] = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
            **self._headers,
        }

        started = time.perf_counter()
        try:
            response = await self._client.post(self._endpoint, json=body, headers=headers)
        except httpx.TimeoutException as exc:
            raise JudgeError(JudgeErrorKind.TIMEOUT, "judge 'google' request timed out") from exc
        except httpx.HTTPError as exc:
            raise JudgeError(
                JudgeErrorKind.CONNECTION,
                f"judge 'google' connection error: {type(exc).__name__}: {exc}",
            ) from exc
        latency_ms = (time.perf_counter() - started) * 1000

        if response.status_code >= 400:
            _raise_http_status_error("google", response)

        try:
            payload = response.json()
        except (json.JSONDecodeError, ValueError):
            raise JudgeError(
                JudgeErrorKind.INVALID_RESPONSE, "judge 'google' returned non-JSON response"
            ) from None

        text = _extract_gemini_text(payload)
        usage = _extract_gemini_usage(payload)
        parsed = parse_json_object(text) if json_schema is not None else None
        return JudgeCompletion(text=text, parsed=parsed, usage=usage, latency_ms=latency_ms)

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


def _extract_gemini_text(payload: Any) -> str:
    if not isinstance(payload, dict):
        raise JudgeError(JudgeErrorKind.INVALID_RESPONSE, "judge 'google' payload is not an object")
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise JudgeError(
            JudgeErrorKind.INVALID_RESPONSE, "judge 'google' response has no candidates"
        )
    first = candidates[0]
    content = first.get("content") if isinstance(first, dict) else None
    parts = content.get("parts") if isinstance(content, dict) else None
    if isinstance(parts, list):
        texts = [str(p.get("text", "")) for p in parts if isinstance(p, dict) and p.get("text")]
        joined = "".join(texts).strip()
        if joined:
            return joined
    raise JudgeError(JudgeErrorKind.INVALID_RESPONSE, "judge 'google' candidate has no text")


def _extract_gemini_usage(payload: dict[str, Any]) -> JudgeUsage:
    raw = payload.get("usageMetadata")
    if not isinstance(raw, dict):
        return JudgeUsage(llm_calls=1)
    in_tok = raw.get("promptTokenCount")
    out_tok = raw.get("candidatesTokenCount")
    return JudgeUsage(
        input_tokens=int(in_tok) if isinstance(in_tok, int) else None,
        output_tokens=int(out_tok) if isinstance(out_tok, int) else None,
        llm_calls=1,
    )


class CustomJudgeProvider(JudgeModel):
    """Wrap any Python class or callable (sync or async) as a :class:`JudgeModel`."""

    def __init__(self, target: Any, *, model: str, provider: str = "custom") -> None:
        self.provider = provider
        self.model = model
        if isinstance(target, type):
            target = target()
        self._target = target

    async def generate(
        self,
        messages: Sequence[JudgeMessage],
        *,
        json_schema: dict[str, Any] | None = None,
        schema_name: str = "judge_evaluation",
    ) -> JudgeCompletion:
        if isinstance(self._target, JudgeModel):
            return await self._target.generate(
                messages, json_schema=json_schema, schema_name=schema_name
            )

        started = time.perf_counter()
        if hasattr(self._target, "generate"):
            raw = self._target.generate(messages, json_schema=json_schema, schema_name=schema_name)
            if inspect.isawaitable(raw):
                raw = await raw
        elif callable(self._target):
            raw = await _invoke_custom_callable(self._target, messages, json_schema, self.model)
        else:
            raise JudgeError(
                JudgeErrorKind.CRASH,
                f"custom judge '{self.model}' is neither callable nor implements generate()",
            )
        latency_ms = (time.perf_counter() - started) * 1000
        return _coerce_custom_completion(raw, json_schema=json_schema, latency_ms=latency_ms)

    async def aclose(self) -> None:
        aclose = getattr(self._target, "aclose", None)
        if callable(aclose):
            res = aclose()
            if inspect.isawaitable(res):
                await res


async def _invoke_custom_callable(
    fn: Callable[..., Any],
    messages: Sequence[JudgeMessage],
    json_schema: dict[str, Any] | None,
    model: str,
) -> Any:
    sig = inspect.signature(fn)
    params = sig.parameters
    prompt_text = "\n\n".join(f"[{m.role.upper()}]\n{m.content}" for m in messages)
    msg_dicts = [{"role": m.role, "content": m.content} for m in messages]
    available: dict[str, Any] = {
        "messages": msg_dicts,
        "prompt": prompt_text,
        "json_schema": json_schema,
        "model": model,
    }
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        kwargs = available
    else:
        kwargs = {name: available[name] for name in params if name in available}
        if not kwargs and len(params) == 1:
            only = next(iter(params))
            kwargs = {only: prompt_text}
    if inspect.iscoroutinefunction(fn):
        return await fn(**kwargs)
    return await asyncio.to_thread(fn, **kwargs)


def _coerce_custom_completion(
    value: Any, *, json_schema: dict[str, Any] | None, latency_ms: float
) -> JudgeCompletion:
    if isinstance(value, JudgeCompletion):
        parsed = value.parsed
        if parsed is None and json_schema is not None and value.text:
            parsed = parse_json_object(value.text)
        return JudgeCompletion(
            text=value.text,
            parsed=parsed,
            usage=value.usage,
            latency_ms=value.latency_ms or latency_ms,
        )
    if isinstance(value, dict):
        return JudgeCompletion(
            text=json.dumps(value),
            parsed=value,
            usage=JudgeUsage(llm_calls=1),
            latency_ms=latency_ms,
        )
    if isinstance(value, str):
        parsed = parse_json_object(value) if json_schema is not None else None
        return JudgeCompletion(
            text=value,
            parsed=parsed,
            usage=JudgeUsage(llm_calls=1),
            latency_ms=latency_ms,
        )
    raise JudgeError(
        JudgeErrorKind.INVALID_RESPONSE,
        f"custom judge returned {type(value).__name__}; expected str, dict, or JudgeCompletion",
    )


ProviderFactory = Callable[
    [JudgeConfig, Path | None, httpx.AsyncClient | None, Mapping[str, str]],
    JudgeModel,
]


def _build_openai_family_factory(spec: ProviderSpec) -> ProviderFactory:
    def _factory(
        config: JudgeConfig,
        base_dir: Path | None,
        client: httpx.AsyncClient | None,
        environ: Mapping[str, str],
    ) -> JudgeModel:
        del base_dir
        endpoint = config.base_url or spec.default_base_url
        if not endpoint:
            raise ConfigError(
                [Issue("judge.base_url", f"base_url is required for provider '{spec.name}'")]
            )
        explicit = config.api_key.get_secret_value() if config.api_key else None
        api_key = _resolve_api_key(explicit, spec.env_vars, environ)
        if spec.requires_api_key and not api_key and client is None:
            env_hint = " or ".join(spec.env_vars)
            raise ConfigError(
                [
                    Issue(
                        "judge.api_key",
                        f"no API key for judge provider '{spec.name}'; set judge.api_key or {env_hint}",
                    )
                ]
            )
        return OpenAICompatibleProvider(
            provider=spec.name,
            model=config.model,
            endpoint=endpoint,
            api_key=api_key,
            schema_style=spec.schema_style,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            headers=config.headers,
            params=config.params,
            timeout_s=config.timeout_s,
            client=client,
        )

    return _factory


def _build_google_provider(
    config: JudgeConfig,
    base_dir: Path | None,
    client: httpx.AsyncClient | None,
    environ: Mapping[str, str],
) -> JudgeModel:
    del base_dir
    explicit = config.api_key.get_secret_value() if config.api_key else None
    api_key = _resolve_api_key(explicit, GoogleGeminiProvider.ENV_VARS, environ)
    if not api_key:
        if client is not None:
            api_key = "test-key"
        else:
            env_hint = " or ".join(GoogleGeminiProvider.ENV_VARS)
            raise ConfigError(
                [
                    Issue(
                        "judge.api_key",
                        f"no API key for judge provider 'google'; set judge.api_key or {env_hint}",
                    )
                ]
            )
    return GoogleGeminiProvider(
        model=config.model,
        api_key=api_key,
        base_url=config.base_url,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        headers=config.headers,
        params=config.params,
        timeout_s=config.timeout_s,
        client=client,
    )


def _build_custom_provider(
    config: JudgeConfig,
    base_dir: Path | None,
    client: httpx.AsyncClient | None,
    environ: Mapping[str, str],
) -> JudgeModel:
    del client, environ
    if not config.target:
        raise ConfigError([Issue("judge.target", "target is required for custom judge provider")])
    target_obj = load_target(config.target, base_dir or Path.cwd())
    return CustomJudgeProvider(target_obj, model=config.model, provider="custom")


PROVIDERS: dict[str, ProviderFactory] = {
    **{name: _build_openai_family_factory(spec) for name, spec in _OPENAI_COMPATIBLE_SPECS.items()},
    "google": _build_google_provider,
    "gemini": _build_google_provider,
    "custom": _build_custom_provider,
}


def register_provider(name: str, factory: ProviderFactory) -> None:
    """Register a custom judge provider factory under ``name``."""
    PROVIDERS[name.strip().lower()] = factory


def build_judge(
    config: JudgeConfig,
    *,
    base_dir: Path | None = None,
    client: httpx.AsyncClient | None = None,
    environ: Mapping[str, str] | None = None,
    override_model: JudgeModel | None = None,
) -> ResilientJudge:
    """Build a :class:`ResilientJudge` from ``config`` (or wrap ``override_model``)."""
    if override_model is not None:
        if isinstance(override_model, ResilientJudge):
            return override_model
        return ResilientJudge(
            override_model,
            timeout_s=config.timeout_s,
            retries=config.retries,
            concurrency=config.concurrency,
            requests_per_minute=config.requests_per_minute,
            cache=config.cache,
        )

    env = os.environ if environ is None else environ
    factory = PROVIDERS.get(config.provider)
    if factory is None:
        known = ", ".join(sorted(PROVIDERS))
        raise ConfigError(
            [
                Issue(
                    "judge.provider",
                    f"unsupported judge provider '{config.provider}'; supported: {known}",
                )
            ]
        )
    inner = factory(config, base_dir, client, env)
    return ResilientJudge(
        inner,
        timeout_s=config.timeout_s,
        retries=config.retries,
        concurrency=config.concurrency,
        requests_per_minute=config.requests_per_minute,
        cache=config.cache,
    )


class JudgePool:
    """Pool and cache :class:`ResilientJudge` instances for default and per-metric overrides."""

    def __init__(
        self,
        base_config: JudgeConfig,
        *,
        base_dir: Path | None = None,
        client: httpx.AsyncClient | None = None,
        environ: Mapping[str, str] | None = None,
        default_judge: JudgeModel | None = None,
    ) -> None:
        self._base = base_config
        self._base_dir = base_dir
        self._client = client
        self._environ = environ
        self._default_override = default_judge
        self._instances: dict[str, ResilientJudge] = {}
        self._owns: list[ResilientJudge] = []
        self._calls_reserved: int = 0
        self._next_turn_seq: int = 0
        self._turn_cv: asyncio.Condition | None = None

    async def acquire_budget_turn(self, turn_seq: int | None) -> None:
        """Wait until ``turn_seq`` reaches the head of the deterministic budget queue."""
        if self._base.max_calls is None or turn_seq is None:
            return
        if self._turn_cv is None:
            self._turn_cv = asyncio.Condition()
        async with self._turn_cv:
            await self._turn_cv.wait_for(lambda: self._next_turn_seq >= turn_seq)

    def release_budget_turn(self, turn_seq: int | None) -> None:
        """Advance the deterministic budget queue past ``turn_seq``."""
        if self._base.max_calls is None or turn_seq is None:
            return
        self._next_turn_seq = max(self._next_turn_seq, turn_seq + 1)

    async def notify_budget_turn(self, turn_seq: int | None) -> None:
        """Advance and wake waiters waiting on deterministic budget turn order."""
        if self._base.max_calls is None or turn_seq is None:
            return
        if self._turn_cv is None:
            self._turn_cv = asyncio.Condition()
        async with self._turn_cv:
            self._next_turn_seq = max(self._next_turn_seq, turn_seq + 1)
            self._turn_cv.notify_all()

    def try_reserve_call(self) -> bool:
        """Reserve one judge-call slot under ``max_calls`` (returns True if unlimited or allowed)."""
        limit = self._base.max_calls
        if limit is not None and self._calls_reserved >= limit:
            return False
        self._calls_reserved += 1
        return True

    @property
    def calls_reserved(self) -> int:
        return self._calls_reserved

    def get(self, metric: JudgeMetricConfig | None = None) -> ResilientJudge:
        """Return the :class:`ResilientJudge` for ``metric`` (using base config by default)."""
        has_override = metric is not None and any(
            [
                metric.provider is not None,
                metric.model is not None,
                metric.temperature is not None,
                metric.api_key is not None,
                metric.base_url is not None,
                metric.target is not None,
                bool(metric.headers),
                bool(metric.params),
            ]
        )
        if not has_override and self._default_override is not None:
            if "default" not in self._instances:
                self._instances["default"] = build_judge(
                    self._base,
                    base_dir=self._base_dir,
                    client=self._client,
                    environ=self._environ,
                    override_model=self._default_override,
                )
            return self._instances["default"]

        eff = self._effective_config(metric) if has_override and metric is not None else self._base
        key = json.dumps(
            {
                "provider": eff.provider,
                "model": eff.model,
                "base_url": eff.base_url,
                "target": eff.target,
                "temperature": eff.temperature,
                "headers": eff.headers,
                "params": eff.params,
                "has_key": bool(eff.api_key),
            },
            sort_keys=True,
            default=str,
        )
        if key not in self._instances:
            judge = build_judge(
                eff,
                base_dir=self._base_dir,
                client=self._client,
                environ=self._environ,
            )
            self._instances[key] = judge
            self._owns.append(judge)
        return self._instances[key]

    def _effective_config(self, metric: JudgeMetricConfig) -> JudgeConfig:
        updates: dict[str, Any] = {}
        for field_name in ("provider", "model", "temperature", "api_key", "base_url", "target"):
            val = getattr(metric, field_name)
            if val is not None:
                updates[field_name] = val
        if metric.headers:
            updates["headers"] = {**self._base.headers, **metric.headers}
        if metric.params:
            updates["params"] = {**self._base.params, **metric.params}
        return self._base.model_copy(update=updates)

    async def aclose(self) -> None:
        for judge in self._owns:
            await judge.aclose()
        self._owns.clear()
        self._instances.clear()
