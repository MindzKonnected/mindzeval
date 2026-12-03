"""Core AI-judge contracts, JSON parsing, and resilient rate-limited execution."""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class JudgeMessage:
    """One prompt message passed to a judge LLM provider."""

    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class JudgeUsage:
    """Token and cost usage reported by a judge LLM call."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    llm_calls: int = 1
    cost_usd: float | None = None


@dataclass(frozen=True)
class JudgeCompletion:
    """Normalized output from any :class:`JudgeModel` provider."""

    text: str
    parsed: dict[str, Any] | None = None
    usage: JudgeUsage = field(default_factory=JudgeUsage)
    latency_ms: float = 0.0


class JudgeErrorKind(StrEnum):
    TIMEOUT = "timeout"
    RATE_LIMITED = "rate_limited"
    CONNECTION = "connection"
    AUTH = "auth"
    BAD_REQUEST = "bad_request"
    CRASH = "crash"
    INVALID_RESPONSE = "invalid_response"


RETRYABLE_JUDGE_ERRORS = frozenset(
    {JudgeErrorKind.TIMEOUT, JudgeErrorKind.RATE_LIMITED, JudgeErrorKind.CONNECTION}
)


class JudgeError(Exception):
    """A judge provider call failed. Recorded in ``evaluator_errors``, never an agent failure."""

    def __init__(
        self,
        kind: JudgeErrorKind,
        message: str,
        *,
        retryable: bool | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.retryable = (kind in RETRYABLE_JUDGE_ERRORS) if retryable is None else retryable


class JudgeModel(ABC):
    """Abstract interface implemented by every built-in and custom AI-judge provider."""

    provider: str = "custom"
    model: str = "unknown"

    @abstractmethod
    async def generate(
        self,
        messages: Sequence[JudgeMessage],
        *,
        json_schema: dict[str, Any] | None = None,
        schema_name: str = "judge_evaluation",
    ) -> JudgeCompletion:
        """Send messages to the judge LLM and return a :class:`JudgeCompletion`."""

    async def aclose(self) -> None:  # noqa: B027 - optional cleanup hook
        """Release underlying HTTP clients or resources."""


def parse_json_object(text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from an LLM reply, tolerating reasoning tags/fences."""
    cleaned = _THINK_BLOCK.sub("", text).strip()
    candidates = [cleaned]

    for match in _CODE_FENCE.finditer(cleaned):
        candidates.append(match.group(1).strip())

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidates.append(cleaned[start : end + 1])

    for candidate in candidates:
        if not candidate:
            continue
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj

    raise JudgeError(
        JudgeErrorKind.INVALID_RESPONSE,
        "judge response did not contain a valid JSON object",
    )


@dataclass
class _InflightCall:
    event: asyncio.Event = field(default_factory=asyncio.Event)
    result: JudgeCompletion | None = None
    error: BaseException | None = None


class ResilientJudge(JudgeModel):
    """Concurrency limits, RPM pacing, timeouts, retries, and caching around any judge model."""

    def __init__(
        self,
        inner: JudgeModel,
        *,
        timeout_s: float = 60.0,
        retries: int = 2,
        concurrency: int = 4,
        requests_per_minute: float | None = None,
        backoff_s: float = 1.0,
        cache: bool = True,
    ) -> None:
        self.inner = inner
        self.provider = inner.provider
        self.model = inner.model
        self._timeout = timeout_s
        self._retries = retries
        self._backoff = backoff_s
        self._semaphore = asyncio.Semaphore(concurrency)
        self._interval = 60.0 / requests_per_minute if requests_per_minute else 0.0
        self._next_slot = 0.0
        self._rate_lock = asyncio.Lock()
        self._cache_enabled = cache
        self._cache: dict[str, JudgeCompletion] = {}
        self._inflight: dict[str, _InflightCall] = {}
        self._cache_lock = asyncio.Lock()
        self.attempts = 0

    async def _wait_for_slot(self) -> None:
        if not self._interval:
            return
        async with self._rate_lock:
            now = time.monotonic()
            wait = self._next_slot - now
            self._next_slot = max(now, self._next_slot) + self._interval
        if wait > 0:
            await asyncio.sleep(wait)

    def _cache_key(
        self,
        messages: Sequence[JudgeMessage],
        json_schema: dict[str, Any] | None,
        schema_name: str,
    ) -> str:
        payload = json.dumps(
            {
                "provider": self.provider,
                "model": self.model,
                "messages": [{"role": m.role, "content": m.content} for m in messages],
                "schema_name": schema_name,
                "json_schema": json_schema,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def is_cached(
        self,
        messages: Sequence[JudgeMessage],
        *,
        json_schema: dict[str, Any] | None = None,
        schema_name: str = "judge_evaluation",
    ) -> bool:
        """Return True when this exact request already has a cached or in-flight result."""
        if not self._cache_enabled:
            return False
        key = self._cache_key(messages, json_schema, schema_name)
        return key in self._cache or key in self._inflight

    async def generate(
        self,
        messages: Sequence[JudgeMessage],
        *,
        json_schema: dict[str, Any] | None = None,
        schema_name: str = "judge_evaluation",
    ) -> JudgeCompletion:
        if not self._cache_enabled:
            return await self._execute_with_retry(
                messages, json_schema=json_schema, schema_name=schema_name
            )

        key = self._cache_key(messages, json_schema, schema_name)
        owner = False
        async with self._cache_lock:
            cached = self._cache.get(key)
            if cached is not None:
                return JudgeCompletion(
                    text=cached.text,
                    parsed=cached.parsed,
                    usage=JudgeUsage(llm_calls=0),
                    latency_ms=0.0,
                )
            entry = self._inflight.get(key)
            if entry is None:
                entry = _InflightCall()
                self._inflight[key] = entry
                owner = True

        if not owner:
            await entry.event.wait()
            if entry.error is not None:
                raise entry.error
            assert entry.result is not None
            return JudgeCompletion(
                text=entry.result.text,
                parsed=entry.result.parsed,
                usage=JudgeUsage(llm_calls=0),
                latency_ms=0.0,
            )

        try:
            result = await self._execute_with_retry(
                messages, json_schema=json_schema, schema_name=schema_name
            )
        except BaseException as exc:
            entry.error = exc
            async with self._cache_lock:
                self._inflight.pop(key, None)
            entry.event.set()
            raise

        entry.result = result
        async with self._cache_lock:
            self._cache[key] = result
            self._inflight.pop(key, None)
        entry.event.set()
        return result

    async def _execute_with_retry(
        self,
        messages: Sequence[JudgeMessage],
        *,
        json_schema: dict[str, Any] | None,
        schema_name: str,
    ) -> JudgeCompletion:
        async with self._semaphore:
            attempt = 0
            while True:
                await self._wait_for_slot()
                self.attempts += 1
                started = time.perf_counter()
                try:
                    completion = await asyncio.wait_for(
                        self.inner.generate(
                            messages, json_schema=json_schema, schema_name=schema_name
                        ),
                        self._timeout,
                    )
                    if completion.latency_ms <= 0:
                        completion = JudgeCompletion(
                            text=completion.text,
                            parsed=completion.parsed,
                            usage=completion.usage,
                            latency_ms=(time.perf_counter() - started) * 1000,
                        )
                    return completion
                except TimeoutError:
                    error = JudgeError(
                        JudgeErrorKind.TIMEOUT,
                        f"judge '{self.provider}:{self.model}' timed out after {self._timeout:g}s",
                    )
                except JudgeError as exc:
                    error = exc

                if not error.retryable or attempt >= self._retries:
                    raise error
                delay = self._backoff * (2**attempt) * (1 + random.random() * 0.25)
                if error.kind is JudgeErrorKind.RATE_LIMITED:
                    delay = max(delay, 5.0 * (attempt + 1))
                attempt += 1
                await asyncio.sleep(delay)

    async def aclose(self) -> None:
        await self.inner.aclose()
