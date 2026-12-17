"""MindzEval: evaluation framework for SQL agents.

Grades the data an agent returns rather than the SQL it writes, validates the
reference answers before trusting them, and scores behaviour (answer / clarify /
decline) in both directions.
"""

from mindzeval._version import __version__
from mindzeval.db import Database, QueryResult
from mindzeval.errors import (
    ConfigError,
    DatabaseError,
    Issue,
    MindzEvalError,
    QueryTimeoutError,
    SQLGuardError,
)
from mindzeval.integrations import (
    cortex_analyst_adapter,
    crewai_adapter,
    cube_adapter,
    databricks_genie_adapter,
    dbt_semantic_adapter,
    google_adk_adapter,
    langchain_sql_adapter,
    langgraph_adapter,
    llamaindex_adapter,
    openai_agents_adapter,
    pydantic_ai_adapter,
)
from mindzeval.loading import (
    Project,
    find_config,
    load_cases,
    load_config,
    load_judge_file,
    load_project,
)
from mindzeval.results import TurnResult, Verdict
from mindzeval.runner import RunResult, run, run_project, select_cases
from mindzeval.schema import (
    AgentResponse,
    Behavior,
    Case,
    CompareMode,
    Config,
    Expectation,
    Tolerance,
    ToleranceOverride,
    Turn,
)
from mindzeval.security import (
    build_security_baseline,
    compare_security_baseline,
    generate_security_cases,
    security_cases_to_yaml,
)

__all__ = [
    "AgentResponse",
    "Behavior",
    "Case",
    "CompareMode",
    "Config",
    "ConfigError",
    "Database",
    "DatabaseError",
    "Expectation",
    "Issue",
    "MindzEvalError",
    "Project",
    "QueryResult",
    "QueryTimeoutError",
    "RunResult",
    "SQLGuardError",
    "Tolerance",
    "ToleranceOverride",
    "Turn",
    "TurnResult",
    "Verdict",
    "__version__",
    "build_security_baseline",
    "compare_security_baseline",
    "cortex_analyst_adapter",
    "crewai_adapter",
    "cube_adapter",
    "databricks_genie_adapter",
    "dbt_semantic_adapter",
    "find_config",
    "generate_security_cases",
    "google_adk_adapter",
    "langchain_sql_adapter",
    "langgraph_adapter",
    "llamaindex_adapter",
    "load_cases",
    "load_config",
    "load_judge_file",
    "load_project",
    "openai_agents_adapter",
    "pydantic_ai_adapter",
    "run",
    "run_project",
    "security_cases_to_yaml",
    "select_cases",
]
