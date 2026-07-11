# RiskForge

[![CI](https://github.com/davidcjw/riskforge/actions/workflows/ci.yml/badge.svg)](https://github.com/davidcjw/riskforge/actions/workflows/ci.yml)

A production-grade, **durable** multi-agent portfolio-risk monitoring system. You
submit a position (`ticker + size + currency`); an autonomous crew of Claude
agents — orchestrated by **Temporal** — fans out to analyse market data, news
sentiment, and combined risk, then returns a structured `RiskReport` that is
persisted durably and survives crashes.

The headline property: **if a worker dies mid-analysis, the workflow resumes
exactly where it left off on restart.** No work is repeated, no LLM call is
re-charged, no state is lost. That durability is the reason this is built on
Temporal rather than a queue + a database, and the [crash-recovery
demo](#crash-recovery-demo) proves it.

![RiskForge risk console — single-page dashboard served at localhost:8000](docs/console.png)

*The web console (`GET /` on the API): submit a position, watch the agent
pipeline (supervisor → market + sentiment → scorer) light up live, then read the
durable `RiskReport` — score gauge, risk level, factors, and recommendation.
Shown here in graceful-degradation mode; with an `ANTHROPIC_API_KEY` or the
`claude_cli` provider the gauge fills with a real model-scored result instead of
the heuristic banner.*

---

## What this demonstrates

- **Durable orchestration** — Temporal workflows + child workflows, signals,
  queries, explicit retry policies, heartbeats, and safe versioning.
- **LLM engineering** — Claude (Sonnet for reasoning, Haiku for fast tasks) called
  only from activities, every response validated through Pydantic, with a circuit
  breaker and graceful degradation.
- **Resilience patterns** — circuit breaker, dead-letter queue, idempotency,
  graceful degradation, per-dependency retry policies.
- **Observability** — OpenTelemetry traces spanning API → workflow → child →
  activity, Prometheus metrics, structured JSON logs with correlation ids.
- **A memory architecture** — a clean boundary between run-scoped *working* memory
  (Redis) and durable *episodic* memory (DynamoDB).

---

## Architecture

> **Interactive diagram:** [open / edit in Excalidraw](https://excalidraw.com/#json=xGQFVSxNIdIXgar_tlnvx,z1CECHxH2iUSPJewCE63Eg)
> — layered view of the API, Temporal orchestration (parent + child-workflow
> fan-out), the activities I/O boundary, the memory layer, and observability.

```
                          ┌─────────────────────────────────────────────┐
  POST /analysis  ──────► │  FastAPI gateway (api/)                      │
  GET  /analysis/{id} ◄── │  • start workflow  • query progress          │
  POST .../cancel   ────► │  • signal cancel   • /health /ready /metrics  │
                          └───────────────┬─────────────────────────────┘
                                          │ start / signal / query
                                          ▼
                          ┌─────────────────────────────────────────────┐
                          │  Temporal server  (durable state + replay)   │
                          └───────────────┬─────────────────────────────┘
                                          │ tasks on riskforge-task-queue
                                          ▼
        ┌───────────────────────────────────────────────────────────────────┐
        │  Worker (worker/)                                                   │
        │                                                                     │
        │   RiskWorkflow (parent)                                            │
        │     1. SupervisorAgent  ──► decompose  (Sonnet)                    │
        │     2. fetch episodic history (versioned step)                     │
        │     3. ┌── AgentWorkflow: Market   ─┐  parallel child workflows    │
        │        └── AgentWorkflow: Sentiment ┘                              │
        │     4. AgentWorkflow: Scorer  (consumes market + sentiment)        │
        │     5. persist report (idempotent)                                 │
        │                                                                     │
        │   Activities (the only place with I/O):                           │
        │     llm_activities ─► Anthropic     market_activities ─► yfinance  │
        │     memory_activities ─► Redis (working) + DynamoDB (episodic)     │
        └───────────────────────────────────────────────────────────────────┘
              │ Redis (scratchpad)     │ DynamoDB / LocalStack (reports + DLQ)
              ▼                        ▼
```

A single OpenTelemetry trace stitches the whole path together (API span →
workflow span → child-workflow spans → activity spans).

### Why the scorer is not parallel with market + sentiment

The brief lists "three specialist agents in parallel," but the risk scorer
*consumes* the market and sentiment analyses — that's a real data dependency, so
it cannot run alongside them. RiskForge runs **market + sentiment in parallel**
(two child workflows via `asyncio.gather`) and then runs the **scorer** once both
are in. Each specialist is still its own child workflow, so the fan-out and
per-agent durability are real; the DAG just reflects the true dependencies.

### Design decisions (deviations from a naïve reading of the brief)

These are deliberate, and they're the most interesting things to talk through:

- **No LangGraph.** Temporal *is* the orchestrator. Each specialist here is a
  linear `fetch → one LLM call → validate`, not a cyclic graph — so LangGraph
  would be a heavy dependency fighting Temporal for the orchestration role. The
  "agents" live as pure prompt+parse modules in `agents/` that activities call;
  this keeps the "why Temporal" story clean and the brains unit-testable.
- **Specialists are child workflows.** Each runs as its own `AgentWorkflow` with
  an independent history and retry policy, so the fan-out is visible and
  independently durable in the Temporal UI.
- **DynamoDB has a GSI on `ticker`.** "Query the last 3 reports for a ticker"
  cannot be served by a `session_id`/`timestamp` key, so the reports table carries
  a `ticker-index` GSI. The base key is `session_id` + `report_id` (= workflow id),
  which makes persistence **idempotent** under retry.
- **Real news, with a labelled fallback.** Scoring sentiment on LLM-invented
  headlines is circular, so RiskForge pulls real headlines from `yfinance` and
  only falls back to clearly-labelled *simulated* headlines when no feed is
  available — the `source` field tracks which.
- **Runs degraded without an API key.** With no `ANTHROPIC_API_KEY`, LLM
  activities return grounded, heuristic results (`confidence=0`) instead of
  failing. This is the graceful-degradation contract and it lets the
  crash-recovery demo run with zero credentials.
- **Postgres is included.** Temporal's `auto-setup` image needs a database; the
  brief omitted it, so `docker-compose.yml` adds `postgresql`.

---

## Why Temporal

**The determinism model.** A Temporal *workflow* is replayed from its event
history to reconstruct state (after a crash, a new worker, a deploy). For replay
to produce identical decisions, workflow code must be **deterministic** — no
clocks, no randomness, no network, no direct I/O. Anything non-deterministic is
pushed into **activities**, whose results are recorded in history and replayed
verbatim rather than re-executed.

**Why every LLM call lives in an activity.** An LLM call is the most
non-deterministic thing imaginable — different output every time, network
failures, latency. If it ran in workflow code, replay would call the model again
and diverge. So in RiskForge **100% of Anthropic calls are inside activities**
(`activities/llm_activities.py`); the workflow only orchestrates. On replay, the
recorded LLM result is reused — the model is never called twice for the same step,
which is also why a crash doesn't re-charge you for tokens already spent.

**How replay enables crash recovery.** When the worker dies mid-run, the workflow
isn't lost — its history is on the Temporal server. A restarted worker replays the
history up to the last completed activity and continues from there. Completed
activities are *not* re-run. See the [demo](#crash-recovery-demo).

**Versioning.** Adding a step to a deployed workflow can break executions already
in flight (their history won't contain the new commands). `RiskWorkflow` gates the
episodic-history step behind `workflow.patched("episodic-context-v1")` to show the
pattern: new runs take the new path, in-flight runs replay deterministically on
the old path.

---

## Memory layer design

Two stores with a deliberate boundary:

| | **Working memory** | **Episodic memory** |
|---|---|---|
| Store | Redis | DynamoDB (LocalStack in dev) |
| Scope | One workflow run | Across all sessions, forever |
| Lifetime | 24h TTL | Durable |
| Holds | Each agent's partial result (a scratchpad) | Completed `RiskReport`s + the DLQ |
| Purpose | Agents/humans inspect each other's in-flight output | "What did we conclude about AAPL last time?" |

The boundary sits exactly at **run lifetime**. Within a run, partial results are
transient and shared cheaply (Redis). Once a run completes, its conclusion is
durable knowledge worth keeping and querying later (DynamoDB) — and the risk
scorer is fed the **last 3 reports for the ticker** as prior context.

Honest note: because Temporal already passes activity results between steps
durably, the workflow uses those arguments as the *source of truth* and treats the
Redis scratchpad as an *inspectable* side-channel (a Redis hiccup never fails an
analysis). The Workflow never touches Redis or DynamoDB directly — only the memory
activities do, preserving determinism.

---

## Resilience patterns

- **Per-dependency retry policies** (`workflows/policies.py`) — every activity has
  an *explicit* policy matched to its failure character: LLM (3 attempts, 2s→30s
  exponential backoff), market data / yfinance (5 attempts, fast), memory (3
  attempts, sub-second). Activities >10s heartbeat.
- **Circuit breaker** (`activities/llm_client.py`) — after 5 consecutive LLM
  failures the breaker opens, logs a critical alert, and **fast-fails** for 60s so
  Temporal's retries don't hammer a provider that's already down; then a half-open
  trial closes or re-opens it. *Honest scope: this is per-worker-process state, not
  distributed.*
- **Graceful degradation** — if the LLM is unavailable (no key, or failing after
  retries) the workflow substitutes a grounded heuristic result rather than
  crashing; if market data is missing, the analysis proceeds on sentiment alone and
  flags the gap (`data_gap`).
- **Idempotency** — every activity derives an idempotency key from
  `workflow_id + activity_name` and logs it; the DynamoDB persist actually *uses*
  it (write keyed by workflow id → a retried persist overwrites, never duplicates).
- **Dead-letter queue** — a workflow that fails terminally writes its reason and
  last-known progress to the `riskforge-dlq` table for triage.

---

## Project layout

```
api/           FastAPI gateway + Pydantic models (the wire format)
workflows/     RiskWorkflow (parent), AgentWorkflow (child), retry policies
activities/    All I/O: llm_activities, market_activities, memory_activities,
               metrics_activities, the Anthropic client + circuit breaker
agents/        Pure prompt builders + parsers + heuristics (the "brains")
memory/        WorkingMemory (Redis), EpisodicMemory (DynamoDB)
observability/ structlog, Prometheus metrics, OpenTelemetry tracing
worker/        Temporal worker entry point
tests/         Pure unit tests, activity tests, workflow tests
```

---

## Running locally

Prerequisites: Docker (the repo was developed with Colima), and optionally an
`ANTHROPIC_API_KEY` (without one it runs degraded — great for the durability demo).

```bash
# 1. Configure (optional — provides your Anthropic key to the api + worker)
cp .env.example .env       # edit ANTHROPIC_API_KEY; or `export ANTHROPIC_API_KEY=...`

# 2. Bring up everything: Temporal (+postgres), Redis, LocalStack, Prometheus,
#    the API, and the worker.
docker compose up --build

# 3. Submit an analysis (mutating routes require the x-api-key header)
curl -s -X POST localhost:8000/analysis \
  -H 'content-type: application/json' \
  -H "x-api-key: $RISKFORGE_API_KEY" \
  -d '{"ticker":"AAPL","size":10000,"currency":"USD","session_id":"demo"}'
# → {"workflow_id":"risk-AAPL-1a2b3c4d","status":"started"}

# 4. Poll status / progress / result (read routes are open — no key needed)
curl -s localhost:8000/analysis/risk-AAPL-1a2b3c4d | python -m json.tool

# 5. Watch it in the Temporal UI
open http://localhost:8080        # parent + child workflows, full history
```

Other endpoints: `GET /health`, `GET /ready` (checks Temporal+Redis+DynamoDB, 503
if any down), `GET /metrics`, `POST /analysis/{id}/cancel`. Prometheus UI:
`http://localhost:9090`.

### API authentication

Mutating / trigger routes (`POST /analysis`, `POST /analysis/{id}/cancel`) require
a shared secret in the `x-api-key` header matching `RISKFORGE_API_KEY`; a wrong or
missing key returns `401`. Read and health routes (`GET /analysis/{id}`,
`/health`, `/ready`, `/metrics`) stay open.

The mutating routes **fail closed**: if `RISKFORGE_API_KEY` is unset they reject
every request with `503`. For a local dev loop that predates auth, set
`RISKFORGE_ALLOW_UNAUTH=1` to keep them open — never do this in a deployed or
public environment. Set a strong random `RISKFORGE_API_KEY` anywhere the API is
reachable.

### Run without Docker (dev loop)

```bash
uv venv --python 3.12 && uv pip install -r requirements-dev.txt
docker compose up temporal postgresql redis localstack   # infra only
source .venv/bin/activate
python -m worker.main &                                   # terminal 1
uvicorn api.main:app --reload                             # terminal 2
```

### LLM provider: API credits vs. your Claude subscription

`LLM_PROVIDER` selects how the LLM activities reach Claude:

- `anthropic` (default) — the metered Anthropic API; needs `ANTHROPIC_API_KEY`.
  ~1–1.5¢ per analysis (2 Sonnet + 2 Haiku calls; see cost note below).
- `claude_cli` — shell out to the local **`claude -p`** headless CLI, billed
  against your **Claude subscription instead of API credits** ($0 metered). The
  worker must run where the `claude` CLI + its auth live — i.e. **on the host,
  not in the container** — so run infra in Docker and the worker on the host:

  ```bash
  docker compose up -d temporal postgresql redis localstack   # infra
  docker compose up -d api                                     # gateway (no LLM calls)
  # worker on the host, talking to the CLI:
  # NB: resolve the *binary*, not a shell alias — if you've aliased `claude`
  # (e.g. `alias claude='claude --permission-mode ...'`), `command -v`/`which`
  # return the alias text, not a path, and every CLI call fails. `whence -p`
  # (zsh) / `type -P` (bash) skip aliases and give the real executable.
  LLM_PROVIDER=claude_cli \
  CLAUDE_CLI_PATH="$(whence -p claude 2>/dev/null || type -P claude 2>/dev/null || echo ~/.local/bin/claude)" \
  python -m worker.main
  ```

  Trade-off: each call loads the full Claude Code context (~30k cached tokens)
  and takes ~4–8s, so a run is ~30–45s (vs ~3s on the API) and consumes Claude
  plan usage — but no API credits. Pure text generation, no tools.

With neither a key nor the CLI, the system runs **degraded** (heuristic scores,
`confidence:0`) — which is all the crash-recovery demo needs.

---

## Crash-recovery demo

This is the point of the whole system. With the stack up (degraded mode is fine —
no key needed):

```bash
# 1. Start an analysis and note the workflow id.
WF=$(curl -s -X POST localhost:8000/analysis -H 'content-type: application/json' \
  -d '{"ticker":"AAPL","size":10000,"session_id":"crash"}' | python -c 'import sys,json;print(json.load(sys.stdin)["workflow_id"])')
echo "$WF"

# 2. While it's running, KILL the worker mid-analysis.
docker compose kill worker

# 3. Confirm it's stuck (the workflow is still "running" — its state is safe on
#    the Temporal server, but nothing is processing it).
curl -s localhost:8000/analysis/$WF | python -m json.tool   # status: running

# 4. Bring the worker back.
docker compose up -d worker

# 5. The workflow RESUMES from the last completed step — already-finished
#    activities are NOT re-run — and completes.
curl -s localhost:8000/analysis/$WF | python -m json.tool   # status: completed, result populated
```

In the Temporal UI (`localhost:8080`) open the workflow and read its **Event
History**: you'll see activities that completed *before* the kill recorded once,
the worker disconnect, then execution continuing after restart — no duplicate
activity executions. That's durable execution.

> Tip: for a longer window to land the kill, watch `docker compose logs -f worker`
> and `kill` it right after the first activity completes.

---

## Observability

**Traces (OpenTelemetry).** Spans are exported to the console in dev
(`OTEL_EXPORTER=console`). Temporal's tracing interceptor is wired into both the
client and the worker, so one trace spans the API call, the parent workflow, each
child workflow, and every activity. Span attributes include `workflow_id`,
`ticker`, and `agent_type`. Find a trace in the `api`/`worker` container logs after
a request:

```bash
docker compose logs api worker | grep -i span
```

**Structured logs.** `structlog` emits JSON in production and a console renderer in
dev. Every line carries `workflow_id` / `ticker` / `agent_type` / `correlation_id`
(the API generates a correlation id per request and returns it in the
`x-correlation-id` header), so one run's whole story is a single grep.

**Metrics (Prometheus).** Each process exposes the metrics it records (the worker
where the work happens, the API for request counts) and Prometheus scrapes both:

| Metric | Type | Labels |
|---|---|---|
| `riskforge_analysis_total` | counter | `status` (started/completed/failed/degraded) |
| `riskforge_llm_call_duration_seconds` | histogram | `model`, `agent` |
| `riskforge_llm_tokens_total` | counter | `model`, `agent`, `type` (input/output/cache_read/cache_creation) |
| `riskforge_llm_cost_usd_total` | counter | `model`, `agent` |
| `riskforge_llm_errors_total` | counter | `model`, `error_type` |
| `riskforge_workflow_active` | gauge | — |

Token usage + standard-rate cost are recorded from each response's `usage` for
both providers — so per-run, per-agent spend is live in Prometheus, not estimated.
`riskforge_llm_cost_usd_total` is input+output at standard rates: real API credits
in `anthropic` mode; an API-equivalent figure in `claude_cli` mode (where the
large cached Claude Code context shows up under `cache_*` tokens but costs $0 in
credits). Example PromQL — cost per completed analysis:
`sum(rate(riskforge_llm_cost_usd_total[1h])) / sum(rate(riskforge_analysis_total{status="completed"}[1h]))`

```bash
curl -s localhost:8000/metrics | grep riskforge   # API process
curl -s localhost:9001/metrics | grep riskforge   # worker process
open http://localhost:9090                          # Prometheus
```

---

## Testing

```bash
uv pip install -r requirements-dev.txt
ruff check .          # lint (clean)
pytest                # unit + activity + workflow tests
```

- **`test_agents.py`** — pure brains: volatility math, heuristic risk, JSON
  extraction, parsers, degraded fallbacks. No infra.
- **`test_activities.py`** — each activity via Temporal's `ActivityEnvironment`
  with the Anthropic call mocked: success, degraded-without-key, parse-failure →
  retry, and the circuit breaker tripping + recovering.
- **`test_workflows.py`** — `RiskWorkflow` + `AgentWorkflow` against a local
  Temporal dev server with all activities mocked: the supervisor → parallel
  children → scorer fan-out and aggregation, the progress query, and the cancel
  signal aborting a run.

---

## Configuration

All config is read once from the environment (`config.py`); nothing reaches for
`os.environ` directly and no secret is hard-coded. **[`.env.example`](.env.example)
is the canonical list** — it enumerates every variable the code consumes, each with
a comment and a safe placeholder. Copy it to `.env` (git-ignored) and fill in what
you need: `cp .env.example .env`. Key knobs: `ANTHROPIC_API_KEY`, `TEMPORAL_HOST`,
`REDIS_URL`, `DYNAMODB_ENDPOINT`, `LOG_LEVEL`, `OTEL_EXPORTER`.

**Safe defaults.** Every value defaults to the conservative, no-op choice so an
empty `.env` runs safely: with no `ANTHROPIC_API_KEY` the LLM activities
short-circuit to the degraded path (`confidence=0`) instead of spending credits,
and the mutating API routes **fail closed** — they reject every request until you
set `RISKFORGE_API_KEY`. The `RISKFORGE_ALLOW_UNAUTH` escape hatch defaults off and
must never be enabled in a deployed/public environment.

**Model routing:** `claude-sonnet-4-6` for supervisor reasoning + final risk
synthesis; `claude-haiku-4-5-20251001` for market summarisation + sentiment
tagging.
```
