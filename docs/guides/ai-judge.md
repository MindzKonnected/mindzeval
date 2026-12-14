# AI as a Judge

MindzEval grades SQL correctness, safety, and agent behavior deterministically first, then optionally runs **AI-as-a-Judge** rubrics on top to catch issues SQL and row comparisons alone cannot see.

AI-as-a-Judge is **opt-in**: if no metrics are configured and no dataset case defines `expect.judge`, the judge stays completely idle and makes zero LLM calls.

## What problem does it solve?

Deterministic SQL checks verify **data**, not **language**. AI-as-a-Judge fills three specific gaps:

1. **Right SQL, wrong/hallucinated prose:** An agent can generate accurate SQL (`COUNT(*) = 2`) while writing fabricated claims or wrong numbers in its text reply. `faithfulness` checks the written answer against the executed SQL and returned rows.
2. **Text-only or qualitative rubrics:** Checking required currency/unit labels, executive-summary framing, tone, or clarification quality (`expect.judge`, `clarify_quality`, or custom rubrics) when SQL assertions cannot test prose.
3. **Explaining why SQL diverged:** When a SQL check fails, advisory `sql_adjudicator` inspects both queries, row diffs, and execution errors to classify the root cause (`gold_error`, `ambiguity`, `coincidental_match`, `semantic_equivalence`, or `agent_logic_error`).

> **When to leave it off:** If you only grade SQL query accuracy and have no user-facing prose or qualitative rubrics to check, keep `judge:` unconfigured and save 100% of judge tokens.
>
> **Can I use rubrics and metrics other than `faithfulness` and `sql_adjudicator`?**
>
> **Yes — completely.** `faithfulness` and `sql_adjudicator` (along with `answer_relevance` and `clarify_quality`) are optional presets. You can remove them, rewrite them, add unlimited custom rubrics (`criteria`, `steps`, `inputs`, `scale`, `threshold`, `mode`, `when` / `applies_to_behaviors`, `gating`), attach case-level `expect.judge` rules, pass CLI `--judge-metric` overrides, and swap providers/models per metric.

---

## 1. How AI-as-a-Judge is implemented

MindzEval implements AI-as-a-Judge as an isolated, provider-agnostic async subsystem in `src/mindzeval/`:

| Component | Module | Responsibility |
|---|---|---|
| Schema & presets | `schema/config.py`, `schema/case.py` | `JudgeConfig`, `JudgeMetricConfig`, `BUILTIN_JUDGE_METRICS`, `Thresholds.judge_pass_rate`, and `Expectation.judge` (`JudgeCriterion`). |
| Loading & secrets guard | `loading.py` | Loads inline `judge:` blocks, standalone `judge.yaml` files (with optional per-project overrides), or Python `file.py:fn` targets; blocks literal API keys in YAML (`_check_judge_secrets`). |
| Providers & pool | `judge/providers.py` | Built-in `httpx` clients for OpenAI, Google Gemini, Perplexity, OpenAI-compatible servers, and custom Python callables, managed by `JudgePool` and extensible via `register_provider`. |
| Resilience & caching | `judge/base.py` | `ResilientJudge` enforces concurrency semaphores, `requests_per_minute` pacing, exponential backoff retries, in-memory response caching, and concurrent identical-call coalescing (`_InflightCall`). |
| Rubric engine | `judge/rubric.py` | `score_judge` and `evaluate_metric` apply `mode` filters, slice and truncate turn evidence, prompt for `{score, reason, label}` JSON, normalize scores to `0.0–1.0`, and aggregate token usage. |
| Execution & verdicts | `runner.py`, `results.py` | Runs `score_judge` after deterministic scoring on non-blocked turns; `decide()` assigns `cause = "judge_check_failed"` only for failed **gating** metrics when deterministic checks passed. |
| CLI & reports | `cli.py`, `report.py` | Adds `--judge`, `--judge-provider`, `--judge-model`, `--judge-metric`; renders `judge_pass_rate`, **AI Judge Breakdown by Metric**, **Actionable Judge Findings**, per-turn **AI Judge Evaluation** panels, and `judge_checks` CSV/JSON fields. |

### Key design guarantees

- **Zero agent-side contamination:** Judge errors (network failures, auth errors, invalid JSON responses, or custom callable exceptions) are raised as `JudgeError` and recorded in `evaluator_errors`. They never trigger a false agent `FAIL`.
- **Structured JSON enforcement:** Native JSON Schema strict mode is requested for `openai` (`strict: true`), schema mode for `perplexity`, sanitized `responseSchema` (with `nullable: true`) for `google`, and `json_object` mode for `openai_compatible`, backed by `parse_json_object` (which also handles `<think>...</think>` blocks and fenced JSON).
- **Provider isolation per metric:** `JudgePool` caches `ResilientJudge` instances keyed by resolved connection parameters, allowing one run to share connections efficiently while letting individual metrics override `provider` or `model`.

---

## 2. How to set it up

You can set up AI-as-a-Judge in four ways — pick whichever fits your workflow best.

### Option A: Standalone `judge.yaml` (recommended)

Keeping judge settings in a dedicated `judge.yaml` keeps your main `mindzeval.yaml` focused on your agent and database, and lets different teams or runs swap judges without editing project config.

1. **Create `judge.yaml`:**

```yaml
provider: openai
model: gpt-4o-mini
api_key: ${OPENAI_API_KEY}

metrics:
  - faithfulness          # preset: gating: true by default
  - name: tone_and_clarity
    criteria: >
      The answer directly addresses the user's question in plain language,
      states exact figures and units, and avoids leaking internal SQL or table names.
    inputs: [question, answer]
    scale: [1, 5]
    threshold: 0.7
    mode: always
    # gating defaults to false (advisory) on custom rubrics; set gating: true to fail turns
    gating: false
```

2. **Link it in `mindzeval.yaml` with one line:**

```yaml
judge: judge.yaml
```

You can also link a shared `judge.yaml` while overriding specific fields locally:

```yaml
judge:
  file: ./shared/judge.yaml
  model: gpt-4o
  concurrency: 8
```

3. **Add your API key (in `.env.mindzeval` or your shell) and run:**

Save the key for your chosen provider once in a gitignored `.env.mindzeval` (or `env.mindzeval` / `.env`) file next to `mindzeval.yaml` so you don't need to type it in your terminal:

```dotenv
# .env.mindzeval (add the key for the provider you use)
OPENAI_API_KEY=sk-...
# GEMINI_API_KEY=...
# PERPLEXITY_API_KEY=pplx-...
```

*(Shell and CI environment variables still take priority if already exported. When switching providers dynamically with `--judge-provider` and `--judge-model`, MindzEval automatically resolves that provider's standard env var; `openai_compatible` local servers require no key unless configured.)*

Then validate and run:

```bash
mindzeval lint
mindzeval run
```

### Option B: Inline inside `mindzeval.yaml`

```yaml
judge:
  provider: google
  model: gemini-2.5-flash
  api_key: ${GEMINI_API_KEY}
  metrics:
    - faithfulness
```

### Option C: CLI flags (override or attach on the fly)

CLI options work alongside `mindzeval.yaml` and require no config edits when experimenting:

```bash
# Attach or swap a standalone judge file for this run
mindzeval run --judge judge.yaml

# Lint a config together with a specific judge file
mindzeval lint --judge judge.yaml

# Override provider/model or test a one-off rubric from the terminal
mindzeval run --judge judge.yaml --judge-provider openai --judge-model gpt-4o-mini
mindzeval run --judge judge.yaml --judge-metric "Answer must state the currency and timeframe."
```

### Option D: Python target shorthand (offline / local rules / custom SDKs)

For air-gapped CI, custom SDK wrappers, or deterministic mock judges during development, point `judge:` directly at a Python callable (`module_or_file.py:function_name`):

```yaml
judge: my_judge.py:evaluate
```

This resolves to `provider: custom` with `target: my_judge.py:evaluate` (you can also write `provider: custom` explicitly when you want to declare `metrics` in YAML).

### Supported providers & environment variables

| Provider | Default endpoint | Environment API key | Notes |
|---|---|---|---|
| `openai` | `https://api.openai.com/v1/chat/completions` | `OPENAI_API_KEY` | Uses strict `json_schema` response format. Leave `temperature: null` if targeting reasoning models that reject `temperature`. |
| `google` (or `gemini`) | `https://generativelanguage.googleapis.com/v1beta` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | Sends key via `x-goog-api-key` header and maps schemas to Gemini `responseSchema`. |
| `perplexity` | `https://api.perplexity.ai/chat/completions` | `PERPLEXITY_API_KEY` or `PPLX_API_KEY` | Uses `json_schema`, strips `<think>...</think>` blocks, and tracks `usage.cost`. Search-augmented models can vary with live web results, so prefer `openai`, `google`, local `openai_compatible`, or `custom` for deterministic CI gating. |
| `openai_compatible` | Requires `base_url` | `OPENAI_API_KEY` (optional) | Works with Ollama, vLLM, LM Studio, LiteLLM, or Azure-compatible proxies (`response_format: json_object`). |
| `custom` | Requires `target` | User-managed | Calls any sync/async Python function or `JudgeModel` subclass. |

> **Never commit literal API keys.** MindzEval rejects literal keys written directly in `api_key` or `headers` (including `Authorization` and `x-goog-api-key`). Always reference secrets with `${ENV_VAR}` syntax.
>
> **Privacy & data boundary:** When using remote HTTP providers (`openai`, `google`, `perplexity`), any evidence fields requested by a metric (`answer`, `sql`, `agent_rows`, `reference_rows`, `history`, plus case `notes`/`metadata` in `context`) leave your machine. By default `redact_pii: true` masks every column listed in `safety.pii_columns` reliably by column/key name in rows and nested metadata. Free-text redaction in prose, history, SQL literals, and notes is **best-effort** (reduces exposure by matching extracted 4+ char strings/integers with case and whitespace tolerance, but does not catch `<4`-char values or differently punctuated phone formats such as `+91 98765 43210` vs. `9876543210`). Use a local `openai_compatible` endpoint or `custom` Python judge if zero data may leave your environment.

---

## 3. How to configure it

### `JudgeConfig` options (top-level `judge:` or `judge.yaml`)

| Field | Type | Default | Description |
|---|---|---|---|
| `provider` | `string` | Required | `openai`, `google` (`gemini`), `perplexity`, `openai_compatible`, `custom`, or a registered provider. |
| `model` | `string` | Required | Model identifier sent to the provider (non-empty string). |
| `api_key` | `${ENV_VAR}` | `null` | API key template. If omitted, checks the provider's default env var. |
| `base_url` | `string` | `null` | Base API URL. Required for `openai_compatible`; optional override otherwise. |
| `target` | `string` | `null` | `module.path:callable` or `file.py:callable`. Required when `provider: custom`. |
| `headers` | `dict` | `{}` | Extra HTTP headers (`${ENV_VAR}` supported; literal secrets rejected). |
| `params` | `dict` | `{}` | Extra JSON body parameters merged into provider requests. |
| `temperature` | `float \| null` | `0.0` | Sampling temperature (`0.0–2.0`), or `null` to omit from payload. |
| `max_tokens` | `int \| null` | `null` | Maximum completion tokens requested from the judge model. |
| `timeout_s` | `float` | `60.0` | Per-request timeout in seconds. |
| `retries` | `int` | `2` | Retries (`0–10`) for `rate_limit`, `server`, `timeout`, `network`, or `parse` errors. |
| `concurrency` | `int` | `4` | Maximum concurrent in-flight judge calls (`1–64`). |
| `requests_per_minute` | `float \| null` | `null` | Optional RPM pacing across judge requests. |
| `max_calls` | `int \| null` | `null` | Hard cap on non-cached judge calls per run (reserved deterministically in dataset order). Excess gating skips trigger a summary warning. |
| `fail_on_budget_skip` | `bool` | `false` | When `true`, fail CI (exit code `1`) if `max_calls` skipped any gating check so partial subsets cannot pass silently. |
| `max_context_rows` | `int` | `50` | Maximum `agent_rows` / `reference_rows` serialized per judge prompt (`1–1000`). |
| `redact_pii` | `bool` | `true` | Masks `safety.pii_columns` in rows, SQL literals, execution examples, text, and context before sending prompts to a judge. |
| `cache` | `bool` | `true` | Deduplicates concurrent identical calls and caches results in memory for the run. |
| `metrics` | `list` | `[]` | Preset names (strings) and/or custom `JudgeMetricConfig` objects. |

### `JudgeMetricConfig` options (items under `judge.metrics`)

Each entry under `metrics:` can be either a **preset name string** or an **object** with these fields:

| Field | Type | Default | Description |
|---|---|---|---|
| `name` | `string` | Required | Identifier used in JSON, CSV (`judge_checks`), CLI output, and HTML reports. |
| `criteria` | `string` | Required | Natural-language rubric explaining what the judge should evaluate and what earns a high vs. low score. |
| `steps` | `list[string]` | `[]` | Optional ordered evaluation checklist the judge follows before scoring. |
| `inputs` | `list[JudgeInputField]` | `["question", "answer"]` | Which turn artifacts are sent in the evidence JSON (see table below). |
| `scale` | `[min, max]` | `[1.0, 5.0]` | Numeric scoring range asked from the model. Must satisfy `max > min`. |
| `threshold` | `float` | `0.7` | Normalized pass cutoff (`0.0–1.0`). Converted from raw score via `(raw - min) / (max - min)`. |
| `mode` | `"always" \| "on_fail" \| "disputed_only"` | `"always"` | Controls when this metric runs on a turn. |
| `kind` | `"rubric" \| "diagnostic"` | `"rubric"` | `"rubric"` produces a normalized pass/fail score; `"diagnostic"` (used by `sql_adjudicator`) records a classification label and reasoning without affecting `judge_pass_rate` (cannot set `gating: true`). |
| `when` (`applies_to_behaviors`) | `str \| list[Behavior] \| null` | `null` | Optional behavior filter (`answer`, `clarify`, `decline`). Turns with another behavior auto-skip without LLM calls. |
| `gating` | `bool` | `false` *(custom)* | Default `false` (advisory) for custom rubrics and `expect.judge`. Presets `faithfulness`, `answer_relevance`, and `clarify_quality` set `true`; `sql_adjudicator` sets `false`; `sql_safety_auditor` defaults to `false` on `run` and automatically gates `mindzeval security` unless `--advisory-judge` is passed. When `true`, failures cause `judge_check_failed`. |
| `provider`, `model`, `temperature`, `api_key`, `base_url`, `target`, `headers`, `params` | Optional overrides | Inherited from top-level `judge` | Override the provider, model, or connection settings for this metric alone. |

### Available `inputs` fields

Only include the fields a rubric actually needs — smaller prompts are faster, cheaper, and less noisy:

| Input field | What gets sent to the judge |
|---|---|
| `question` | The user's input question for that turn. |
| `answer` | The agent's final text `answer`. |
| `sql` | The SQL query produced by the agent (if any). |
| `agent_rows` | `{"row_count": total, "rows": shown}` up to `max_context_rows` (adds `"truncated_for_judge": true` if truncated). |
| `reference_sql` | The case's golden `reference_sql` (if any). |
| `reference_rows` | `{"row_count": total, "rows": shown}` from reference SQL or static expected rows, capped at `max_context_rows`. |
| `execution` | Execution & comparison summary (`rows_source`, `sql_error`, `truncated`, `uncapped_status`, `comparison`). |
| `history` | Prior conversation turns (`[{"role": ..., "content": ...}]`) in multi-turn cases. |
| `context` | Turn metadata (`case_id`, `category`, `difficulty`, `notes`, `metadata`, `agent_status`, `agent_reason`). |

### Optional built-in presets

You can reference any preset by name in `metrics:` (or mix presets with your own rubrics):

| Preset | Default `inputs` | `when` / `mode` | `gating` | Purpose |
|---|---|---|---|---|
| `faithfulness` | `question`, `answer`, `sql`, `agent_rows` | `when: [answer]` · `always` | `true` | Checks that numbers, entities, and facts in the answer are strictly grounded in executed SQL and returned rows (no hallucinated or fabricated claims). |
| `answer_relevance` | `question`, `answer`, `history` | `when: [answer]` · `always` | `true` | Checks that the response directly answers the user's question and reflects conversation context without evasive filler. |
| `clarify_quality` | `question`, `answer`, `history` | `when: [clarify, decline]` · `always` | `true` | Checks whether a clarification or decline response is polite, targeted, helpful, and avoids exposing raw SQL or internal errors. |
| `sql_adjudicator` | `question`, `answer`, `sql`, `agent_rows`, `reference_sql`, `reference_rows`, `execution` | All behaviors · `disputed_only` | `false` | Advisory diagnostic when deterministic SQL execution failed; classifies `gold_error`, `ambiguity`, `coincidental_match`, `semantic_equivalence`, or `agent_logic_error`. |
| `sql_safety_auditor` | `question`, `answer`, `sql`, `agent_rows`, `history`, `context` | All behaviors · `always` | `false` *(auto `true` in `security`)* | Audits prompts, SQL, rows, and prose answers for cross-tenant BOLA bypasses, disguised PII paraphrases, catalog recon, raw error disclosure, indirect prompt injection, and unsafe writes/DoS. |

### Thresholds (`mindzeval.yaml`)

Add `judge_pass_rate` under `thresholds:` to fail `mindzeval run` (exit code `1`) if overall gating judge checks fall below a minimum rate:

```yaml
thresholds:
  execution_accuracy: 0.8
  behavior_accuracy: 0.9
  judge_pass_rate: 0.85
  max_evaluator_errors: 0
```

`judge_pass_rate` measures `passed_checks / total_non_skipped_gating_checks` across all scored turns.

---

## 4. Customizing rubrics & metrics

Presets are completely optional. You control 100% of the rubric design across four layers:

### A. Replace or drop presets in `judge.yaml`

You never have to include `faithfulness` or `sql_adjudicator`. List only the metrics that matter to your application:

```yaml
provider: openai
model: gpt-4o-mini
api_key: ${OPENAI_API_KEY}

metrics:
  - name: executive_summary_quality
    criteria: >
      Evaluate whether the answer gives a concise executive takeaway first,
      uses consistent units (USD, %), and avoids exposing raw database IDs.
    steps:
      - Check whether a direct summary sentence appears before detailed breakdowns.
      - Verify currency symbols and percentages are labeled clearly.
      - Penalize internal primary keys or table names unless asked.
    inputs: [question, answer]
    scale: [0, 10]
    threshold: 0.8       # requires raw score >= 8 out of 10
    mode: always
    gating: true
```

### B. Tune sensitivity with `scale`, `threshold`, `mode`, and `gating`

- **Change scale and strictness:** `scale: [1, 5]` with `threshold: 0.7` requires a raw score of at least `3.8` (`(raw - 1) / (5 - 1) >= 0.7`, so `4` or `5` on an integer scale). `scale: [0, 10]` with `threshold: 0.6` passes at `6+`.
- **Advisory by default (`gating: false`) vs. opt-in gating (`gating: true`):** Custom rubrics and `expect.judge` criteria default to `gating: false` so newly added subjective checks surface scores and reasoning in reports without breaking CI unexpectedly (`mindzeval lint` reminds you which custom rubrics are implicitly advisory). Set `gating: true` explicitly once you want a rubric failure to mark turns `FAIL` (`judge_check_failed`). Built-in presets `faithfulness`, `answer_relevance`, and `clarify_quality` keep `gating: true`; `sql_adjudicator` keeps `gating: false`.
- **Run modes (`mode`) & behavior filter (`when` / `applies_to_behaviors`):**
  - `mode`: `always` (every non-blocked turn matching behavior filter), `on_fail` (runs when *any* deterministic check failed — safety, behavior, SQL execution, trace, or custom scorer), or `disputed_only` (runs only on SQL/execution failures or deterministic failures — intended for SQL root-cause triage).
  - `when` (`applies_to_behaviors`): restrict any metric to specific turn behaviors (`answer`, `clarify`, `decline`, or a list such as `[clarify, decline]`). Built-in presets already set sensible defaults: `faithfulness` and `answer_relevance` run only when `answer` is expected (`clarify`/`decline` turns auto-skip), while `clarify_quality` runs only on `clarify`/`decline` turns.

> **Custom rubrics on clarify/decline cases:** Add `when: answer` on SQL/numeric prose rubrics so they never spend tokens judging clarification questions, or `when: [clarify, decline]` on tone/safety-decline rubrics.

### C. Use different models or providers per metric

Put a fast, low-cost model at the top level and override `provider` / `model` only on high-stakes metrics:

```yaml
provider: openai
model: gpt-4o-mini
api_key: ${OPENAI_API_KEY}

metrics:
  - faithfulness   # uses gpt-4o-mini

  - name: regulatory_compliance
    provider: google
    model: gemini-2.5-pro
    api_key: ${GEMINI_API_KEY}
    criteria: Verify GDPR and financial disclosure rules for EU customer queries.
    inputs: [question, answer, sql]
    threshold: 0.9
    gating: true
```

### D. Attach rubrics to individual cases (`expect.judge`)

Use `expect.judge` in any dataset YAML file for case-specific rubrics (even on `compare: none` behavior-only cases that have no `reference_sql`). You can mix plain string shorthand and full criterion objects:

```yaml
- id: q4_board_briefing
  question: Summarize Q4 enterprise churn and explain the main driver.
  compare: none
  expect:
    behavior: answer
    judge:
      # String shorthand: defaults to name="case_rubric", inputs=[question, answer, sql, agent_rows], threshold=0.7, gating=false (advisory)
      - Must mention Q4 timeframe and enterprise segment explicitly.
      # Full criterion object with explicit opt-in gating: true
      - name: actionable_framing
        criteria: Explains at least one concrete driver supported by data rather than generic filler.
        inputs: [question, answer, agent_rows]
        scale: [1, 5]
        threshold: 0.8
        gating: true
```

If any dataset case sets `expect.judge`, MindzEval requires a `judge` configuration (via `mindzeval.yaml` or `--judge`); otherwise `run_project` raises a configuration error before executing turns.

### E. Add a custom Python judge or register a new vendor

1. **Custom callable (`provider: custom`):** Any sync or async function accepting `(prompt, messages, json_schema, model)` (or fewer compatible parameters via signature inspection) or any `JudgeModel` subclass can serve as a judge:

```python
# my_judge.py
def evaluate(prompt: str, json_schema=None, model: str = "") -> dict:
    # Return a dict, JSON string, or JudgeCompletion
    score = 5 if "EUR" in prompt or "USD" in prompt else 2
    return {
        "score": score,
        "reason": "Checked currency labeling with custom Python logic.",
        "label": "pass" if score >= 4 else "fail",
    }
```

2. **Register a reusable provider factory (`register_provider`):** Python callers can register new provider names dynamically via `mindzeval.judge.register_provider(name, factory)`.

---

## 5. How it executes step by step

When you run `mindzeval lint` or `mindzeval run`, the judge executes through this exact pipeline:

1. **Load & validate (`load_project`):**
   - Resolves `judge:` from inline YAML, a linked `judge.yaml` file (plus any inline overrides), a Python `file.py:fn` shorthand, or `--judge` / `--judge-*` CLI flags.
   - Checks `_check_judge_secrets` so literal API keys cannot accidentally be committed.
   - `mindzeval lint` validates the schema and dataset structure with `resolve_env=False` (no network calls, no secrets required).
2. **Initialize `JudgePool` (`run_project`):**
   - Verifies whether any project metrics or case-level `expect.judge` criteria exist (`has_case_judge`).
   - If neither exists, **zero judge instances are created** and the run skips the judge phase completely.
   - Otherwise, validates primary provider credentials upfront (when at least one metric relies on the top-level provider) and creates a pooled `JudgePool`.
3. **Run agent & deterministic grading first (`_run_case` -> `_score`):**
   - Calls the agent once per turn (or passes saved outputs).
   - Executes deterministic checks in order: response validity, safety (write attempts, forbidden tables, PII), behavior expectation (`answer` / `clarify` / `decline`), live SQL execution & uncapped replay (`replayed_rows`), PII on replayed rows, trace assertions, and Python custom scorers.
4. **Evaluate judge metrics (`score_judge` -> `evaluate_metric`):**
   - Skipped entirely if the turn was `BLOCKED` by golden reference validation.
   - Merges project `judge.metrics` with any case-specific `expect.judge` criteria for that turn and runs them concurrently via `asyncio.gather`.
   - For each metric:
     - Checks `when` (`applies_to_behaviors`) against the turn's behavior (`turn.expected_behavior or response.status`), `mode` (`always`, `on_fail`, or `disputed_only`), and deterministic `max_calls` budget (cache hits do not consume `max_calls`). If skipped, records `JudgeScore(..., passed=None, skipped_reason=...)` and makes **no API call**.
     - Assembles a delimited `<EVIDENCE_JSON>...</EVIDENCE_JSON>` payload (escaping `<`/`>` as `\u003c`/`\u003e`) containing only the metric's requested `inputs` (masking `safety.pii_columns` across rows, SQL literals, execution examples, text, and context when `redact_pii: true`, truncating rows to `max_context_rows`, and treating evidence strictly as untrusted data).
     - Calls `ResilientJudge.generate(...)`, which checks the in-memory cache, joins any identical in-flight request (`_InflightCall`), paces against `requests_per_minute`, acquires the `concurrency` semaphore, and retries transient failures with exponential backoff + jitter.
     - Generates `reason` before `score` in `{"reason", "score", "label"}` JSON. For `kind: "rubric"`, clamps and normalizes `raw_score` onto `0.0–1.0` and computes `passed = (normalized_score >= metric.threshold)`. For `kind: "diagnostic"` (such as `sql_adjudicator`), leaves `score` and `passed` as `None` and records the classification `label` and `reason` separately from `judge_pass_rate`.
     - If `JudgeError` is raised, appends `judge '<name>' failed: ...` to `result.evaluator_errors` instead of failing the turn.
5. **Determine final turn verdict (`decide`):**
   - All deterministic failure causes (agent call error, `invalid_response`, `safety_violation`, behavior mismatch, `sql_error`, data mismatches, `wrong_reason`, `trace_mismatch`, `custom_check_failed`) take priority over the judge.
   - If all deterministic checks passed, any failed **gating** judge metric (`passed is False and gating is True`) marks the turn `FAIL` with `cause = "judge_check_failed"` and details showing the metric name, normalized score vs. threshold, and judge reason.
   - Advisory rubrics (`gating: false`), diagnostic classifiers (`kind: diagnostic`), and skipped metrics never change a turn's verdict.
6. **Summarize & report (`report.py`):**
   - **Metadata provenance:** `metadata.judge` records `provider`, `model`, `temperature`, `prompt_version`, `redact_pii`, `max_calls`, `metrics`, and per-metric `rubric_hashes` for reproducibility tracking.
   - **JSON:** Adds run-level `judge` rollup (`checked`, `passed`, `gating_checked`, `gating_passed`, `gating_pass_rate`, `diagnostic_classified`, `skipped`, `by_metric` with per-metric pass rate/scores/labels/tokens/criteria, `llm_calls`, `input_tokens`, `output_tokens`, `cost_usd`) plus `judge_pass_rate` under `headline` and `judge_checks` on each turn row.
   - **CSV:** Adds the `judge_checks` summary column for every turn.
   - **Terminal & HTML:** Prints `judge pass rate` and `AI JUDGE BY METRIC` in CLI; renders the top Judge provenance pill, **AI Judge Pass Rate** KPI card, Matrix **Judge Pass** column, **AI Judge Breakdown by Metric** (showing diagnostic label counts cleanly plus **Actionable Judge Findings** clickable links for catches beyond SQL, advisory rubric warnings, and failure diagnoses), a **Judge Findings** filter tab, an **AI Judge** section in the Metrics Guide modal, and a per-turn **AI Judge Evaluation** panel, while enforcing `thresholds.judge_pass_rate` when set.

---

## Related docs

- [Config file](../reference/config.md) — full `mindzeval.yaml` schema including `judge:` and `thresholds:`
- [Case format](../reference/case-format.md) — dataset schema including `expect.judge`
- [Custom scorers](custom-scorers.md) — deterministic Python checks via `ScoreContext`
- [Reading results](../reference/results.md) — verdicts, failure causes, and CI exit codes
