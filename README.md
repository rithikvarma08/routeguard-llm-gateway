# RouteGuard LLM Gateway

A small, inspectable LLM gateway between applications and Groq models. It routes each request to a cheap or strong model, retries and falls back on provider failures, caches successful responses, logs every call to SQLite, and ships an agent benchmark that measures whether routing is safe.

## Problem statement

Applications that call LLMs usually pick one of two defaults:

- Send every request to the strongest model. Quality is good, but cost is high on simple prompts.
- Send every request to the cheapest model. Cost is low, but harder tasks fail or need retries.

Production gateways solve this, but they hide the parts that matter when you need to reason about cost, reliability, and quality. This project builds those parts explicitly:

- Route each request by task difficulty, with an explainable reason.
- Survive timeouts, HTTP 429s, and HTTP 5xx responses with retries and fallback.
- Cache repeated work and avoid paying twice for the same request.
- Write one audit row per request with model, route, reason, tokens, latency, cost, cache status, and error.
- Prove routing is safe with a 30-task agent exam under three policies: always-cheap, always-strong, and router.

Constraints: Python 3.11+, FastAPI, httpx, SQLite, an in-memory cache, Groq's OpenAI-compatible API, pytest, Docker, and GitHub Actions. No Redis, Postgres, AWS, or extra frontend. API keys live only in `.env`, which is gitignored and never hardcoded.

## What we got

A working gateway plus a completed 30-task experiment. The numbers below are from one real run on 2026-11-22, stored in `results/experiment/`.

| Policy | Pass rate | Answer | Tool | Step | Total cost | Avg latency | Easy | Medium | Hard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| always-cheap | 96.7% | 96.7% | 100.0% | 96.7% | $0.004922 | 3361 ms | 100.0% | 100.0% | 90.0% |
| always-strong | 100.0% | 100.0% | 100.0% | 100.0% | $0.006822 | 2948 ms | 100.0% | 100.0% | 100.0% |
| router | 100.0% | 100.0% | 100.0% | 100.0% | $0.005453 | 2562 ms | 100.0% | 100.0% | 100.0% |

Headline results:

- The router passed **30/30 tasks**, matching always-strong with a **0.00-point pass-rate gap**.
- The router cut cost **20.07% versus always-strong**.
- The router cost **10.78% more than always-cheap**, but gained the one hard task that always-cheap missed, reaching 100%.
- At the task level, 15 tasks stayed entirely on the cheap model; the strong model was used for at least one step in the other 15.
- **63 mocked tests pass** without making real API calls. CI runs the full suite plus a 3-task eval subset through the real eval runner.

Every run writes:

- `results/experiment/experiment.json`: all policies and the comparison.
- `results/experiment/{policy}_tasks.json`: per-task scores and tool usage.
- `results/experiment/{policy}_summary.json`: pass rate and scores by difficulty.
- `results/experiment/traces/{policy}/{task_id}.json`: full step and tool trace.
- `results/experiment/results.md`: Markdown results table.
- `results/experiment/cost_vs_pass_rate.png`: cost-versus-quality chart.

![Cost versus pass rate](results/experiment/cost_vs_pass_rate.png)

## Topics covered

- **API and service design:** async FastAPI endpoints, Pydantic request/response models, startup/lifespan handling, and clean HTTP error mapping.
- **LLM provider integration:** async httpx client, OpenAI-compatible chat completions, token usage extraction, and Groq model configuration.
- **Routing:** a weighted rule-based classifier behind a `Router` protocol, policy overrides, and a logged human-readable route reason.
- **Reliability engineering:** retryable-versus-permanent error classification, exponential backoff, fallback to the other model, and bounded failure behavior.
- **Caching:** in-memory TTL plus LRU eviction, cache keys that include model, messages, tools, temperature, and token limit, and deliberate exclusion of failures and fallbacks.
- **Observability and cost accounting:** one SQLite row per request via SQLAlchemy, token and latency tracking, per-request USD cost, cache-hit accounting, and error rows.
- **Agentic tool use:** OpenAI-compatible tool schemas, a 6-step agent loop, three local tools, repeat-call detection, and full execution traces.
- **Evaluation design:** 30 tasks split easy/medium/hard, three independent scorers, and an all-three-must-pass rule.
- **Experiment design:** always-cheap versus always-strong versus router, cache disabled, temperature 0, identical prompts and tools, and per-difficulty/per-scorer breakdowns.
- **Reporting:** JSON summaries, per-task results, persisted traces, a Markdown table, and a matplotlib cost-versus-pass-rate chart.
- **Testing:** pytest with mocked providers, async tests through httpx ASGI transport, deterministic fixtures, and a real 3-task eval smoke test.
- **DevOps and security:** Docker image, GitHub Actions CI without secrets, `.env`-only API keys, and no committed credentials.

## How to run

Requires Python 3.11+ and a Groq API key. Commands are PowerShell on Windows.

### 1. Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
notepad .env
```

Set `GROQ_API_KEY` in `.env`. The file is gitignored. If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

### 2. Start the gateway

```powershell
uvicorn app.main:app --reload
```

The service listens on `http://127.0.0.1:8000`. Interactive API docs are at `http://127.0.0.1:8000/docs`.

Check that it is alive:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

```json
{"status":"ok","service":"routeguard","version":"0.1.0","gateway_ready":true}
```

### 3. Send a request

```powershell
$body = @{
  messages = @(@{ role = "user"; content = "What is 12 * 7?" })
  policy = "auto"
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/chat `
  -ContentType "application/json" -Body $body
```

`policy` is `auto`, `cheap`, or `strong`. A hard prompt such as `Compare 3 kg for $12 versus 5 kg for $18` should route to the strong model.

### 4. Inspect the request log

```powershell
python -c "import sqlite3; c=sqlite3.connect('data/routeguard.db'); print(*c.execute('select timestamp, model, route, input_tokens, output_tokens, cost_usd, cache_hit, status from request_logs order by timestamp desc limit 10').fetchall(), sep='\n')"
```

### 5. Run the tests

```powershell
pytest -q
```

The suite uses mocked providers and needs no API key.

### 6. Run the experiment

```powershell
python scripts/run_experiment.py --output-dir results/experiment
```

Run one policy:

```powershell
python scripts/run_evals.py --policy router --output-dir results/evals
```

Run a cheaper subset first:

```powershell
python scripts/run_experiment.py --task-ids easy_01,easy_03,easy_05 --output-dir results/smoke
```

The experiment makes real Groq calls and writes the artifacts listed in **What we got**.

### 7. Docker

```bash
docker build -t routeguard .
docker run --rm -p 8000:8000 --env-file .env routeguard
```

CI runs the full mocked test suite and a 3-task eval subset through the real eval runner on every push. It never calls Groq and needs no secret.

## Architecture

```mermaid
flowchart TD
    Client[App / agent] --> API[POST /v1/chat]
    API --> Router{RuleBasedRouter}
    Router -->|easy| Cheap[openai/gpt-oss-20b]
    Router -->|hard| Strong[openai/gpt-oss-120b]
    Router -->|policy override| Cheap
    Router -->|policy override| Strong

    Cheap --> Cache{Response cache}
    Strong --> Cache
    Cache -->|hit| Log[(SQLite request_logs)]
    Cache -->|miss| Groq[Groq OpenAI-compatible API]

    Groq -->|timeout / 429 / 5xx| Retry[Retry with exponential backoff]
    Retry -->|exhausted| Fallback[Fallback model]
    Fallback --> Groq
    Groq -->|success| Log
    Log --> Response[model, route, reason, tokens, latency, cost]

    Agent[Agent loop + 3 tools] -->|every LLM call| API
    Evals[Eval runner: 3 policies] --> Agent
    Evals --> Artifacts[results/ + cost_vs_pass_rate.png]
```

## Project layout

```
app/
  main.py              FastAPI app and /v1/chat
  config.py            model names, prices, settings
  router.py            weighted rule router
  gateway.py           routing, cache, retries, fallback, logging
  db.py                SQLAlchemy model and SQLite setup
  cache.py             in-memory TTL + LRU cache
  providers/groq.py    httpx client for Groq
  agent/               agent loop, prompts, tools
  evals/               30 tasks, scorers, experiment runner, report
scripts/               run_evals.py and run_experiment.py
tests/                 mocked-provider tests and 3-task eval smoke test
results/               generated traces, summaries, table, chart
```

## API

`POST /v1/chat`

```json
{
  "messages": [{"role": "user", "content": "What is 12 * 7?"}],
  "policy": "auto",
  "use_cache": true
}
```

`policy` is `auto`, `cheap`, or `strong`. `tools` and `tool_choice` are optional OpenAI-compatible fields. The response includes the final model, route, route reason, content, tool calls, tokens, latency, cost, cache hit, and status.

`GET /health` returns a small liveness payload: service name, version, and whether the gateway is initialized. It does not call Groq.

Every request that reaches the gateway writes one row to `request_logs`: `id`, `timestamp`, `model`, `route`, `route_reason`, `input_tokens`, `output_tokens`, `latency_ms`, `cost_usd`, `cache_hit`, `status`, `error`. A fallback request is still one row: `route` is the route chosen first, `model` is the model that actually answered, and the reason records the fallback.

## Design decisions

- **One gateway path.** The API, agent, and eval runner all use the same `Gateway.chat()` method. Routing, cache, retries, fallback, cost, and logging cannot drift between callers.
- **Rules first, classifier later.** The router is a weighted rule set behind a small `Router` protocol. Replacing it with an ML classifier means implementing one method; the gateway does not change.
- **Log failures too.** A failed request still gets a row with `status="error"`, zero tokens, zero cost, and the attempt history. Cache hits also get a row, with zero new tokens and zero cost.
- **SQLite and an in-process cache.** This is deliberately small and single-process. No Redis, Postgres, or cloud services. The schema and cache interface are the parts to replace at larger scale.
- **Cache off for experiments.** The experiment measures routing quality and model cost. A cache hit from a previous policy would contaminate that comparison, so eval agents call the gateway with `use_cache=False`.
- **Native tool calling.** The agent uses OpenAI-compatible tool schemas, not a custom text protocol. The first LLM call forces a tool call; later calls let the model decide when it has enough information.
- **Deterministic scoring.** The three scorers are separate functions. The experiment uses `temperature=0`, the same system prompt, and the same tools for all three policies.

## Cost calculation

One config file, `app/config.py`, holds model IDs and prices. Prices are USD per 1M tokens, checked 2026-11-22 at <https://console.groq.com/docs/models>. Verify current prices before running.

| Tier | Groq model | Input / 1M | Output / 1M |
| --- | --- | ---: | ---: |
| cheap | `openai/gpt-oss-20b` | $0.075 | $0.30 |
| strong | `openai/gpt-oss-120b` | $0.15 | $0.60 |

```
cost_usd = (input_tokens * input_price + output_tokens * output_price) / 1,000,000
```

Example: 1,000 input and 500 output tokens on the cheap model costs `(1000 * 0.075 + 500 * 0.30) / 1,000,000 = $0.000225`. A cache hit costs $0. A fallback is priced with the model that actually answered.

## Failure handling

- **Retryable:** timeout, transport error, HTTP 429, and HTTP 5xx.
- **Retry policy:** up to 2 retries per model (3 attempts), exponential backoff `0.5s, 1s`, capped at 8s.
- **Fallback:** after the primary model exhausts its retries, try the other model with the same retry policy.
- **Non-retryable:** other 4xx responses fail fast; they usually mean a bad request or bad key, so a different model will not help.
- **Total failure:** return HTTP 502 with the request ID, and log one error row. Successful primary responses are cached; failures and fallback responses are not.
- **Logging:** route reason includes how many attempts failed, whether a fallback happened, and which model served the request.

## How the router decides

The router scores the last user message. A score of **2 or more** selects the strong model. Signals are additive:

| Signal | Weight |
| --- | ---: |
| Code present (fence, `def`, `class`, `import`, `SELECT`, traceback, braces) | +2 |
| Reasoning keyword (`prove`, `debug`, `derive`, `analyze`, `compare`, `optimize`, ...) | +2 |
| Tool use required | +1 |
| Multiple tool intents (calculator + lookup + text/date) | +1 |
| Multi-step word problem (2+ numbers and 2+ sentences) | +1 |
| Multi-step language (`then`, `first`, `both`, ...) | +1 |
| Prompt longer than 500 chars / 1200 chars | +1 / +2 |
| Two or more question marks | +1 |

`calculate` is a tool intent, not automatically a hard signal. A single arithmetic step is cheap-model work. A request that needs a lookup and a calculation, or a debug task with code, crosses the threshold.

Examples:

| Prompt | Route | Why |
| --- | --- | --- |
| `What is 12 * 7?` | cheap | one tool intent, score 1 |
| `How many words are in ...?` | cheap | one text tool intent, score 1 |
| `How many letters are in the capital of Canada?` | strong | lookup + text intents, score 2 |
| `Compare 3 kg for $12 versus 5 kg for $18` | strong | `compare` + calculation + word problem |
| `Debug this Python expression ...` | strong | `debug` + code/calculation |

The logged `route_reason` lists every signal and the final score. To replace the router, implement `Router.route(messages, tools) -> RouteDecision` and inject it into `Gateway`.

## Agent and eval scoring

The agent has three tools:

- `calculator`: safe AST arithmetic, including `sqrt`, `abs`, and `round`.
- `lookup`: a small local dictionary (capitals, chemical symbols, planets, etc.).
- `text_date`: `word_count`, `letter_count`, `reverse`, `day_of_week`, `days_between`.

The agent loop is capped at 6 LLM steps. It must call a tool first, reads tool results, and stops on `FINAL ANSWER: ...`. Repeating the same tool with the same arguments stops the run and marks it as a loop. Every LLM step is a gateway call, so the trace has model, route, tokens, latency, cost, tool arguments, and tool results.

The exam has 30 tasks in `app/evals/tasks.json`: 10 easy, 10 medium, 10 hard. Each task stores `id`, `question`, `difficulty`, `expected_answer`, `expected_tools`, and `max_steps`.

Three scorers, one function each in `app/evals/scorers.py`:

1. **Answer scorer.** Normalizes case, whitespace, punctuation, thousands separators, and common units (`°C`, `degrees Celsius`, `m/s`, `meters per second`). Numbers compare with a small tolerance. Short text must match after normalization.
2. **Tool scorer.** Compares the set of tools used with `expected_tools`. Missing and unnecessary tools fail the scorer. The score is the F1 of precision and recall; a task passes only when the sets match.
3. **Step scorer.** Passes only if the agent finished with a final answer within `max_steps`, did not hit the step limit, and did not repeat a tool call.

A task passes only when all three scorers pass. The experiment also reports each scorer separately.

## Why not LiteLLM or Portkey?

Those are production gateways with many providers, budgets, and dashboards. Using one here would hide the parts this project is meant to show: routing, retries, fallback, cache keys, cost math, and one-row-per-request logging. The differentiator is the eval harness that runs the same agent exam under three policies and proves whether routing is safe. LiteLLM or Portkey could replace the provider layer later; they would not replace the router experiment or the scorers.

## Scope and limits

SQLite and the in-memory cache are single-process. The router is intentionally simple and the 30-task exam is small. Results depend on the exact Groq model versions and prices at run time. These limits are documented rather than hidden, and each piece has a clear replacement point.
