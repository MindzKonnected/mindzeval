"""Dynamic, pluggable AI-as-a-Judge providers and rubric evaluation."""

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
from mindzeval.judge.providers import (
    PROVIDERS,
    CustomJudgeProvider,
    GoogleGeminiProvider,
    JudgePool,
    OpenAICompatibleProvider,
    ProviderFactory,
    ProviderSpec,
    build_judge,
    register_provider,
)
from mindzeval.judge.rubric import (
    PROMPT_VERSION,
    JudgeScore,
    evaluate_metric,
    metric_rubric_hash,
    score_judge,
)

__all__ = [
    "PROMPT_VERSION",
    "PROVIDERS",
    "CustomJudgeProvider",
    "GoogleGeminiProvider",
    "JudgeCompletion",
    "JudgeError",
    "JudgeErrorKind",
    "JudgeMessage",
    "JudgeModel",
    "JudgePool",
    "JudgeScore",
    "JudgeUsage",
    "OpenAICompatibleProvider",
    "ProviderFactory",
    "ProviderSpec",
    "ResilientJudge",
    "build_judge",
    "evaluate_metric",
    "metric_rubric_hash",
    "parse_json_object",
    "register_provider",
    "score_judge",
]
