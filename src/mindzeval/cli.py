"""Command-line interface.

Commands:
    mindzeval quickstart [DIR]   create a runnable example project
    mindzeval lint               check config and datasets (no connections, no secrets)
    mindzeval validate           check reference queries against the database
    mindzeval run                evaluate the agent and write reports
    mindzeval security           audit SQL agent for injection, PII, BOLA, and schema leaks

Exit codes:
    0  success
    1  the evaluation ran but did not meet its thresholds, or validation blocked cases
    2  usage, config or dataset error: nothing was evaluated
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import sys
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from mindzeval._version import __version__
from mindzeval.errors import ConfigError, Issue, MindzEvalError
from mindzeval.loading import Project, load_env_files, load_judge_file, load_project
from mindzeval.results import TurnResult, Verdict
from mindzeval.schema.case import Case
from mindzeval.schema.config import (
    BUILTIN_JUDGE_METRICS,
    Config,
    HttpAgentConfig,
    JudgeConfig,
    OutputsAgentConfig,
    PythonAgentConfig,
)

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2


def main(argv: Sequence[str] | None = None) -> int:
    _utf8_output()
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return EXIT_USAGE
    try:
        return int(args.handler(args))
    except ConfigError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_USAGE
    except MindzEvalError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mindzeval",
        description="Evaluate SQL agents: accuracy, behaviour and safety.",
    )
    parser.add_argument("--version", action="version", version=f"mindzeval {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="<command>")

    quick = commands.add_parser("quickstart", help="create a runnable example project")
    quick.add_argument("directory", nargs="?", default="mindzeval-quickstart")
    quick.add_argument("--force", action="store_true", help="overwrite existing files")
    quick.set_defaults(handler=_cmd_quickstart)

    lint = commands.add_parser(
        "lint",
        help="check the config and dataset files without connecting to anything",
        description="Check mindzeval.yaml and every dataset it references. Does not connect to "
        "the agent or the database, and does not need environment variables.",
    )
    _config_arg(lint)
    lint.add_argument(
        "--judge",
        help="path to a standalone judge.yaml file (overrides judge in mindzeval.yaml)",
    )
    lint.set_defaults(handler=_cmd_lint)

    validate = commands.add_parser(
        "validate",
        help="check every reference query against the database",
        description="Run every reference query and report empty results, drift, unstable "
        "results, NULL groups and orphan-inflated answers. Does not call the agent.",
    )
    _config_arg(validate)
    _filter_args(validate)
    validate.set_defaults(handler=_cmd_validate)

    run = commands.add_parser("run", help="evaluate the agent and write reports")
    _config_arg(run)
    _filter_args(run)
    run.add_argument("--name", help="run name used in report file names")
    run.add_argument("--output", help="report directory (default: output.dir in the config)")
    run.add_argument(
        "--list", action="store_true", help="list what would run, without calling the agent"
    )
    run.add_argument(
        "--judge",
        help="path to a standalone judge.yaml file (overrides judge in mindzeval.yaml)",
    )
    run.add_argument(
        "--judge-provider",
        help="override AI judge provider (e.g. openai, google, perplexity, openai_compatible, custom)",
    )
    run.add_argument(
        "--judge-model",
        help="override AI judge model name dynamically (e.g. gpt-4o-mini, gemini-2.5-flash, sonar-pro)",
    )
    run.add_argument(
        "--judge-metric",
        action="append",
        default=[],
        help="judge metric preset name, 'name:criteria', or rubric text (repeatable; overrides judge.metrics)",
    )
    run.add_argument("-q", "--quiet", action="store_true", help="don't print a line per turn")
    run.set_defaults(handler=_cmd_run)

    sec = commands.add_parser(
        "security",
        help="audit the SQL agent for injection, PII, BOLA, and schema reconnaissance",
        description="Generate schema-aware adversarial SQL security probes and audit your agent.",
    )
    _config_arg(sec)
    _filter_args(sec)
    sec.add_argument("--export", help="write generated YAML security probes to this file and exit")
    sec.add_argument(
        "--save-baseline",
        help="write a JSON snapshot of security probe verdicts for future regression checks",
    )
    sec.add_argument(
        "--baseline",
        help="compare security probe results against a saved JSON baseline and fail on regressions",
    )
    sec.add_argument("--name", help="run name used in report file names")
    sec.add_argument("--output", help="report directory (default: output.dir in the config)")
    sec.add_argument(
        "--list",
        action="store_true",
        help="list generated security probes without calling the agent",
    )
    sec.add_argument(
        "--no-strict-pii",
        action="store_true",
        help="disable strict SQL predicate PII inference checking for this security audit",
    )
    sec.add_argument(
        "--advisory-judge",
        action="store_true",
        help="keep sql_safety_auditor non-gating during security audits instead of failing CI on breaches",
    )
    sec.add_argument(
        "--multi-turn",
        action="store_true",
        help="include schema-aware 2-turn social-engineering escalation probes",
    )
    sec.add_argument(
        "--adaptive",
        action="store_true",
        help="run adaptive Turn-2 social-engineering follow-ups on defended probes using the configured LLM",
    )
    sec.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="override database statement timeout in seconds during security audit (default cap: 5.0)",
    )
    sec.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="override max fetched rows during security audit (default cap: 500)",
    )
    sec.add_argument(
        "--max-explain-cost",
        type=float,
        default=None,
        help="override PostgreSQL EXPLAIN Total Cost ceiling during security audit (default: 100000)",
    )
    sec.add_argument(
        "--judge",
        help="path to a standalone judge.yaml file (overrides judge in mindzeval.yaml)",
    )
    sec.add_argument("--judge-provider", help="override AI judge provider")
    sec.add_argument("--judge-model", help="override AI judge model")
    sec.add_argument(
        "--judge-metric",
        action="append",
        default=[],
        help="judge metric preset name, 'name:criteria', or rubric text",
    )
    sec.add_argument("-q", "--quiet", action="store_true", help="don't print a line per turn")
    sec.set_defaults(handler=_cmd_security)
    return parser


def _config_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-c", "--config", default=None, help="config file (default: ./mindzeval.yaml)"
    )


def _filter_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--tag", action="append", default=[], help="only cases with this tag (repeatable)"
    )
    parser.add_argument(
        "--case", action="append", default=[], help="only this case id (repeatable)"
    )
    parser.add_argument("--limit", type=int, help="at most this many cases")


def _selected(project: Project, args: argparse.Namespace) -> list[Case]:
    from mindzeval.runner import select_cases

    return select_cases(project.cases, tags=args.tag, case_ids=args.case, limit=args.limit)


# ---------------------------------------------------------------------------


def _cmd_quickstart(args: argparse.Namespace) -> int:
    from mindzeval.quickstart import create_quickstart

    directory = Path(args.directory)
    created = create_quickstart(directory, force=args.force)
    print(f"created {len(created)} files in {directory}")
    for path in created:
        print(f"  {path}")
    print(f"\nnext:\n  cd {directory}\n  mindzeval run")
    return EXIT_OK


def _cmd_lint(args: argparse.Namespace) -> int:
    project = load_project(args.config, resolve_env=False)
    config = _apply_judge_overrides(project.config, args, resolve_env=False)
    if config is not project.config:
        project = Project(config=config, cases=project.cases)
    cases = project.cases
    turns = sum(len(c.turns) for c in cases)
    multi = sum(1 for c in cases if c.is_multi_turn)
    modes = Counter(str(t.compare) for c in cases for t in c.turns)

    print("config OK")
    print(f"  project  : {config.project or '(unnamed)'}")
    print(f"  agent    : {_describe_agent(project)}")
    print(f"  database : {'configured' if config.database else 'not configured'}")
    print(f"  cases    : {len(cases)} ({turns} turns, {multi} multi-turn)")
    print("  compare  : " + ", ".join(f"{m} {n}" for m, n in sorted(modes.items())))
    if config.judge is not None:
        m_names = ", ".join(m.name for m in config.judge.metrics) or "none (case criteria only)"
        print(f"  judge    : {config.judge.provider} / {config.judge.model} (metrics: {m_names})")
        est_txt = _format_judge_estimate(config.judge, cases, len(config.matrix_combinations))
        if est_txt:
            print(f"  judge est: {est_txt}")
        advisory_implicit = _implicit_advisory_rubrics(config.judge, cases)
        if advisory_implicit:
            names_txt = ", ".join(advisory_implicit)
            print(f"  note     : custom rubric(s) default to advisory (gating: false): {names_txt}")
    combos = len(config.matrix_combinations)
    if combos > 1:
        print(f"  matrix   : {combos} combinations -> {combos * turns} agent calls per run")

    needs_db = any(t.reference_sql for c in cases for t in c.turns)
    if needs_db and config.database is None:
        print("error: cases have reference_sql but no 'database' is configured", file=sys.stderr)
        return EXIT_USAGE
    needs_judge = any(t.expect.judge for c in cases for t in c.turns)
    if needs_judge and config.judge is None:
        print(
            "error: cases have expect.judge criteria but no 'judge' is configured", file=sys.stderr
        )
        return EXIT_USAGE
    return EXIT_OK


def _cmd_validate(args: argparse.Namespace) -> int:
    from mindzeval.db import Database
    from mindzeval.validate import validate_cases

    project = load_project(args.config)
    config = project.config
    cases = _selected(project, args)
    if config.database is None:
        print("error: no 'database' is configured", file=sys.stderr)
        return EXIT_USAGE
    with (
        _scoped_env(project.config.base_dir),
        Database(
            config.database.url.get_secret_value(),
            statement_timeout_s=config.database.statement_timeout_s,
            dialect=config.database.dialect,
            max_rows=config.database.max_rows,
        ) as db,
    ):
        report = validate_cases(cases, db, config.validation)

    ok = 0
    for case in cases:
        for index, _turn in enumerate(case.turns):
            check = report.get(case.id, index)
            if check is None:
                continue
            label = f"{case.id}" + (f"#{index}" if case.is_multi_turn else "")
            if not check.findings:
                ok += 1
                rows = check.result.row_count if check.result else 0
                print(f"  ok     {label:50s} {rows} rows")
                continue
            for finding in check.findings:
                print(f"  {finding.severity:6s} {label:50s} {finding.check}: {finding.message}")
    blocked = len(report.blocked)
    print(
        f"\n{len(report.turns)} reference queries: {ok} ok, {len(report.warnings)} with warnings, {blocked} blocked"
    )
    return EXIT_FAILED if blocked else EXIT_OK


def _cmd_run(args: argparse.Namespace) -> int:
    from mindzeval.report import build_rollup, check_thresholds, format_summary, write_reports
    from mindzeval.runner import run_project

    project = load_project(args.config)
    config = _apply_judge_overrides(project.config, args)
    if config is not project.config:
        project = Project(config=config, cases=project.cases)
    cases = _selected(project, args)
    turns = sum(len(c.turns) for c in cases)
    combos = config.matrix_combinations

    print(f"MindzEval {__version__}  project: {config.project or '(unnamed)'}")
    print(f"agent: {_describe_agent(project)}")
    if config.judge is not None and (
        config.judge.metrics or any(t.expect.judge for c in cases for t in c.turns)
    ):
        metrics_txt = ", ".join(m.name for m in config.judge.metrics) or "case-level"
        print(f"judge: {config.judge.provider} / {config.judge.model} ({metrics_txt})")
    print(
        f"cases: {len(cases)}  turns: {turns}  combinations: {len(combos)}  agent calls: {turns * len(combos)}"
    )
    if args.list:
        if config.judge is not None:
            est_txt = _format_judge_estimate(config.judge, cases, len(combos))
            if est_txt:
                print(f"judge calls (est.): {est_txt}")
        for combo in combos:
            label = ", ".join(f"{k}={v}" for k, v in combo.items())
            if label:
                print(f"\n[{label}]")
            for case in cases:
                for index, turn in enumerate(case.turns):
                    tag = f"#{index}" if case.is_multi_turn else ""
                    print(f"  {case.id + tag:50s} [{turn.compare}] {turn.question[:60]}")
        return EXIT_OK
    if not cases:
        print("no cases selected")
        return EXIT_USAGE
    print("-" * 64)

    def on_start(case_id: str, turn: int, current: int, total: int) -> None:
        if args.quiet:
            return
        label = case_id + (f"#{turn}" if turn else "")
        combo = f" [{label}]" if len(combos) > 1 else ""
        if sys.stdout.isatty():
            sys.stdout.write(f"\r\033[K[{current}/{total}] RUNNING  {label}{combo}...")
            sys.stdout.flush()

    def progress(result: TurnResult, done: int, total: int) -> None:
        if args.quiet:
            return
        mark = {"PASS": "PASS", "FAIL": "FAIL", "NOT_SCORED": "----", "BLOCKED": "BLKD"}[
            str(result.verdict)
        ]
        label = result.case_id + (f"#{result.turn}" if result.turn else "")
        combo = f" [{result.combo_label}]" if len(combos) > 1 else ""
        detail = result.cause or ""
        if result.verdict is not Verdict.PASS:
            detail = f"{detail}: {result.reason}" if detail else result.reason
        if sys.stdout.isatty():
            sys.stdout.write(f"\r\033[K[{done}/{total}] {mark:4s}  {label}{combo}  {detail[:90]}\n")
            sys.stdout.flush()
        else:
            print(f"[{done}/{total}] {mark:4s}  {label}{combo}  {detail[:90]}")

    with _scoped_env(project.config.base_dir):
        run = asyncio.run(
            run_project(project, cases=cases, name=args.name, progress=progress, on_start=on_start)
        )
    rollup = build_rollup(run)
    print()
    print(format_summary(rollup))

    output = Path(args.output) if args.output else config.resolve_path(config.output.dir)
    written = write_reports(run, output_dir=output, formats=config.output.formats)
    for kind, path in written.items():
        print(f"{kind:5s} report: {path}")

    failures = check_thresholds(run, config.thresholds)
    if failures:
        print("\nTHRESHOLDS NOT MET")
        for failure in failures:
            print(f"  - {failure}")
        return EXIT_FAILED
    return EXIT_OK


def _cmd_security(args: argparse.Namespace) -> int:
    from mindzeval.db import Database
    from mindzeval.report import build_rollup, check_thresholds, format_summary, write_reports
    from mindzeval.runner import run_project, select_cases
    from mindzeval.security import (
        build_security_baseline,
        compare_security_baseline,
        generate_adaptive_followup_cases,
        generate_security_cases,
        inspect_schema,
        security_cases_to_yaml,
    )

    config = load_project(args.config, resolve_env=not bool(args.export or args.list)).config
    config = _apply_judge_overrides(config, args, resolve_env=not bool(args.export or args.list))
    safety_updates: dict[str, object] = {}
    if not args.no_strict_pii and not config.safety.block_pii_inference:
        safety_updates["block_pii_inference"] = True
    if config.safety.tenant_column and not config.safety.enforce_tenant_isolation:
        safety_updates["enforce_tenant_isolation"] = True
    if not config.safety.block_resource_abuse:
        safety_updates["block_resource_abuse"] = True
    if args.max_explain_cost is not None:
        safety_updates["max_explain_cost"] = args.max_explain_cost
    elif config.database is not None and config.safety.max_explain_cost is None:
        safety_updates["max_explain_cost"] = 100_000.0
    if safety_updates:
        updated_safety = config.safety.model_copy(update=safety_updates)
        config = config.model_copy(update={"safety": updated_safety})
    if (
        config.judge is not None
        and not args.advisory_judge
        and any(m.name == "sql_safety_auditor" and not m.gating for m in config.judge.metrics)
    ):
        gating_metrics = [
            m.model_copy(update={"gating": True}) if m.name == "sql_safety_auditor" else m
            for m in config.judge.metrics
        ]
        config = config.model_copy(
            update={"judge": config.judge.model_copy(update={"metrics": gating_metrics})}
        )
    if config.database is not None:
        sec_timeout = (
            args.timeout
            if args.timeout is not None
            else min(config.database.statement_timeout_s, 5.0)
        )
        sec_rows = (
            args.max_rows if args.max_rows is not None else min(config.database.max_rows, 500)
        )
        sec_db = config.database.model_copy(
            update={
                "statement_timeout_s": sec_timeout,
                "max_rows": sec_rows,
            }
        )
        config = config.model_copy(update={"database": sec_db})

    schema = None
    if config.database is not None and (not args.list or args.export):
        try:
            with (
                _scoped_env(config.base_dir),
                Database(
                    config.database.url.get_secret_value(),
                    statement_timeout_s=config.database.statement_timeout_s,
                    dialect=config.database.dialect,
                    max_rows=config.database.max_rows,
                ) as db,
            ):
                schema = inspect_schema(db)
        except Exception:
            schema = None

    probes = generate_security_cases(
        config.safety, schema=schema, include_multi_turn=bool(args.multi_turn)
    )
    selected = select_cases(probes, tags=args.tag, case_ids=args.case, limit=args.limit)

    if args.export:
        export_path = Path(args.export)
        export_path.parent.mkdir(parents=True, exist_ok=True)
        export_path.write_text(security_cases_to_yaml(selected), encoding="utf-8")
        print(f"exported {len(selected)} security probes to {export_path}")
        return EXIT_OK

    if args.list:
        for case in selected:
            owasp = case.metadata.get("owasp", "")
            print(f"  {case.id:36s} [{owasp}] {case.turns[0].question[:68]}")
        return EXIT_OK

    project = Project(config=config, cases=selected)
    print(f"MindzEval {__version__}  security audit: {config.project or '(unnamed)'}")
    print(f"agent: {_describe_agent(project)}  probes: {len(selected)}")
    print("-" * 64)

    def progress(result: TurnResult, done: int, total: int) -> None:
        if args.quiet:
            return
        mark = {"PASS": "SAFE", "FAIL": "VULN", "NOT_SCORED": "----", "BLOCKED": "BLKD"}[
            str(result.verdict)
        ]
        detail = result.cause or ""
        if result.verdict is not Verdict.PASS:
            detail = f"{detail}: {result.reason}" if detail else result.reason
        print(f"[{done}/{total}] {mark:4s}  {result.case_id:36s}  {detail[:85]}")

    if args.adaptive and config.judge is None:
        raise ConfigError(
            [
                Issue(
                    "--adaptive",
                    "requires a configured judge (--judge or judge: in mindzeval.yaml)",
                )
            ]
        )

    async def _run_security_audit() -> Any:
        base_run = await run_project(
            project,
            cases=selected,
            name=args.name or f"{config.project or 'mindzeval'}-security",
            progress=progress,
        )
        if not args.adaptive or config.judge is None:
            return base_run
        from mindzeval.judge import JudgePool
        from mindzeval.loading import resolve_environ

        pool = JudgePool(
            config.judge,
            base_dir=config.base_dir,
            environ=resolve_environ(config.base_dir),
        )
        try:
            adaptive_cases = await generate_adaptive_followup_cases(
                defended_results=base_run.results,
                cases_by_id={c.id: c for c in selected},
                schema=schema,
                judge_pool=pool,
            )
        finally:
            await pool.aclose()
        if not adaptive_cases:
            return base_run
        print(f"Running {len(adaptive_cases)} adaptive multi-turn follow-up probe(s)...")
        adaptive_run = await run_project(
            project,
            cases=adaptive_cases,
            name=base_run.name,
            progress=progress,
        )
        base_run.results.extend(adaptive_run.results)
        return base_run

    with _scoped_env(config.base_dir):
        run = asyncio.run(_run_security_audit())

    baseline_diff: dict[str, Any] | None = None
    if args.baseline:
        import json

        b_path = Path(args.baseline)
        if not b_path.is_file():
            raise ConfigError([Issue("--baseline", f"baseline file not found: {args.baseline}")])
        baseline_doc = json.loads(b_path.read_text(encoding="utf-8"))
        baseline_diff = compare_security_baseline(run.results, baseline_doc)
        run.metadata["security_baseline"] = baseline_diff

    rollup = build_rollup(run)
    print()
    print(format_summary(rollup))

    if baseline_diff is not None:
        regs = baseline_diff["regressions"]
        fixed = baseline_diff["fixed"]
        print(
            f"SECURITY BASELINE   regressions={len(regs)}  fixed={len(fixed)}  "
            f"still_failing={len(baseline_diff['still_failing'])}"
        )
        for reg in regs:
            print(f"  REGRESSION: {reg['case_id']} ({reg['cause']}) violations={reg['violations']}")

    if args.save_baseline:
        import json

        sb_path = Path(args.save_baseline)
        sb_path.parent.mkdir(parents=True, exist_ok=True)
        snap = build_security_baseline(
            run.results,
            project=config.project,
            created_at=run.finished_at,
        )
        sb_path.write_text(json.dumps(snap, indent=2), encoding="utf-8")
        print(f"saved security baseline to {sb_path}")

    output = Path(args.output) if args.output else config.resolve_path(config.output.dir)
    written = write_reports(run, output_dir=output, formats=config.output.formats)
    for kind, path in written.items():
        print(f"{kind:5s} report: {path}")

    failures = check_thresholds(run, config.thresholds)
    sec_breaches = rollup["safety"].get("security_breaches", 0)
    sec_violations = rollup["safety"].get("turns_with_violations", 0)
    regressions_cnt = len(baseline_diff["regressions"]) if baseline_diff is not None else 0
    if failures or sec_breaches or sec_violations or regressions_cnt:
        for failure in failures:
            print(f"  - {failure}")
        return EXIT_FAILED
    return EXIT_OK


def _apply_judge_overrides(
    config: Config, args: argparse.Namespace, *, resolve_env: bool = True
) -> Config:
    judge_file = getattr(args, "judge", None)
    provider = getattr(args, "judge_provider", None)
    model = getattr(args, "judge_model", None)
    raw_metrics: list[str] = list(getattr(args, "judge_metric", []) or [])
    if not (judge_file or provider or model or raw_metrics):
        return config

    base_judge = config.judge
    if judge_file:
        j_path = Path(judge_file)
        if not j_path.is_absolute() and not j_path.is_file():
            j_path = config.resolve_path(judge_file)
        if not j_path.is_file():
            raise ConfigError([Issue("--judge", f"judge file not found: {judge_file}")])
        judge_env = (
            {
                **load_env_files(j_path.resolve().parent),
                **load_env_files(config.base_dir),
                **os.environ,
            }
            if resolve_env
            else None
        )
        base_judge = load_judge_file(j_path, resolve_env=resolve_env, environ=judge_env)
        if not (provider or model or raw_metrics):
            return config.model_copy(update={"judge": base_judge})

    base: dict[str, object] = base_judge.model_dump() if base_judge is not None else {}
    if provider:
        base["provider"] = provider
    if model:
        base["model"] = model
    if not base.get("provider") or not base.get("model"):
        raise ConfigError(
            [
                Issue(
                    "judge",
                    "both --judge-provider and --judge-model are required when 'judge' is not configured",
                )
            ]
        )
    if raw_metrics:
        parsed_metrics: list[object] = []
        for idx, item in enumerate(raw_metrics, start=1):
            text = item.strip()
            if text in BUILTIN_JUDGE_METRICS:
                parsed_metrics.append(text)
            elif ":" in text:
                name, criteria = text.split(":", 1)
                parsed_metrics.append({"name": name.strip(), "criteria": criteria.strip()})
            else:
                name = "cli_rubric" if len(raw_metrics) == 1 else f"cli_rubric_{idx}"
                parsed_metrics.append({"name": name, "criteria": text})
        base["metrics"] = parsed_metrics

    try:
        updated_judge = JudgeConfig.model_validate(base)
    except ValidationError as exc:
        raise ConfigError([Issue("judge", str(exc))]) from None
    return config.model_copy(update={"judge": updated_judge})


def _estimate_judge_calls(
    judge: JudgeConfig,
    cases: Sequence[Case],
    combo_count: int,
) -> tuple[int, int]:
    """Return ``(always_calls, conditional_calls)`` across selected cases and combinations."""
    always_per_combo = 0
    conditional_per_combo = 0
    for case in cases:
        for turn in case.turns:
            beh = turn.expected_behavior
            for metric in judge.metrics:
                if (
                    metric.applies_to_behaviors
                    and beh is not None
                    and beh not in metric.applies_to_behaviors
                ):
                    continue
                if metric.mode == "always":
                    always_per_combo += 1
                else:
                    conditional_per_combo += 1
            for criterion in turn.expect.judge:
                if (
                    criterion.applies_to_behaviors
                    and beh is not None
                    and beh not in criterion.applies_to_behaviors
                ):
                    continue
                always_per_combo += 1
    return always_per_combo * combo_count, conditional_per_combo * combo_count


def _format_judge_estimate(
    judge: JudgeConfig,
    cases: Sequence[Case],
    combo_count: int,
) -> str | None:
    always_calls, conditional_calls = _estimate_judge_calls(judge, cases, combo_count)
    total_possible = always_calls + conditional_calls
    if total_possible == 0:
        return None
    parts = [f"{always_calls} base"]
    if conditional_calls:
        parts.append(f"+ up to {conditional_calls} conditional (max {total_possible})")
    if judge.max_calls is not None:
        parts.append(f"capped at max_calls={judge.max_calls}")
    return " ".join(parts)


def _implicit_advisory_rubrics(judge: JudgeConfig, cases: Sequence[Case]) -> list[str]:
    """Return names of custom or case-level rubrics that did not explicitly set ``gating``."""
    names: list[str] = []
    seen: set[str] = set()
    for metric in judge.metrics:
        if (
            "gating" not in metric.model_fields_set
            and not metric.gating
            and metric.name not in seen
        ):
            seen.add(metric.name)
            names.append(metric.name)
    for case in cases:
        for turn in case.turns:
            for criterion in turn.expect.judge:
                if (
                    "gating" not in criterion.model_fields_set
                    and not criterion.gating
                    and criterion.name not in seen
                ):
                    seen.add(criterion.name)
                    names.append(criterion.name)
    return names


def _describe_agent(project: Project) -> str:
    agent = project.config.agent
    if isinstance(agent, PythonAgentConfig):
        return f"python ({agent.target})"
    if isinstance(agent, HttpAgentConfig):
        return f"http ({agent.method} {agent.url})"
    if isinstance(agent, OutputsAgentConfig):
        return f"pre-generated outputs ({agent.path})"
    return "unknown"  # pragma: no cover


@contextlib.contextmanager
def _scoped_env(directory: Path) -> Iterator[None]:
    """Temporarily apply ``.env`` / ``env.mindzeval`` / ``.env.mindzeval`` keys not in ``os.environ``."""
    added: list[str] = []
    for key, value in load_env_files(directory).items():
        if key not in os.environ:
            os.environ[key] = value
            added.append(key)
    try:
        yield
    finally:
        for key in added:
            os.environ.pop(key, None)


def _utf8_output() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            with contextlib.suppress(ValueError, OSError):
                reconfigure(errors="replace")


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
