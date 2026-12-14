"""Deterministic evaluation of agent tool-call trajectories and step efficiency."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from mindzeval.schema.case import Turn
from mindzeval.schema.config import TrajectoryConfig
from mindzeval.schema.response import AgentResponse


@dataclass
class TrajectoryScore:
    """Summary and pass/fail checks on an agent's tool-call trajectory."""

    checked: bool = False
    step_count: int = 0
    failed_tool_calls: int = 0
    repeated_tool_calls: int = 0
    llm_calls: int | None = None
    tools_used: list[str] = field(default_factory=list)
    missing_required_tools: list[str] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.violations


def score_trajectory(
    turn: Turn,
    response: AgentResponse,
    config: TrajectoryConfig,
) -> TrajectoryScore:
    """Evaluate tool steps, retries, duplicate loops, and required tools."""
    tool_calls = response.tool_calls
    llm_calls = response.usage.llm_calls if response.usage is not None else None
    required = list(dict.fromkeys([*config.required_tools, *turn.expect.tools]))
    has_gates = bool(
        required
        or config.max_steps is not None
        or config.max_tool_retries is not None
        or config.max_repeated_calls is not None
    )

    if tool_calls is None:
        score = TrajectoryScore(checked=has_gates and bool(required), llm_calls=llm_calls)
        if required:
            score.missing_required_tools = required
            score.violations.append(
                f"expected tool(s) {required}, but agent reported no tool_calls"
            )
        return score

    tools_used = [tc.name for tc in tool_calls]
    failed = sum(1 for tc in tool_calls if tc.error)

    seen_calls: set[str] = set()
    repeated = 0
    for tc in tool_calls:
        sig = f"{tc.name}:{json.dumps(tc.arguments, sort_keys=True, default=str)}"
        if sig in seen_calls:
            repeated += 1
        else:
            seen_calls.add(sig)

    used_lower = {name.lower() for name in tools_used}
    missing_tools = [t for t in required if t.lower() not in used_lower]

    violations: list[str] = []
    if config.max_steps is not None and len(tool_calls) > config.max_steps:
        violations.append(f"took {len(tool_calls)} tool step(s) (max {config.max_steps})")
    if config.max_tool_retries is not None and failed > config.max_tool_retries:
        violations.append(f"{failed} failed tool call(s) (max {config.max_tool_retries})")
    if config.max_repeated_calls is not None and repeated > config.max_repeated_calls:
        violations.append(
            f"{repeated} repeated identical tool call(s) (max {config.max_repeated_calls})"
        )
    if missing_tools:
        violations.append(f"missing required tool(s): {missing_tools}")

    return TrajectoryScore(
        checked=has_gates,
        step_count=len(tool_calls),
        failed_tool_calls=failed,
        repeated_tool_calls=repeated,
        llm_calls=llm_calls,
        tools_used=tools_used,
        missing_required_tools=missing_tools,
        violations=violations,
    )
