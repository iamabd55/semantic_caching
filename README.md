# Semantic Caching Gateway for LLM APIs

A FastAPI gateway that reuses responses to identical and similar LLM requests. Run the [local demo](#running-the-system) to send a prompt twice and see the second request hit the cache.

> On 36 fresh challenge pairs, the gateway with deterministic numeric, unit, and negation checks got 32 reuse decisions right, compared with 19 for GPTCache’s ALBERT ONNX evaluator. Median CPU lookup took 8.13 ms versus 31.32 ms. [Guard evaluation](./evaluation/reuse_guard_report.md)

---

## Problem

Applications calling LLM APIs repeatedly receive requests that mean the same thing but are worded differently:

```text
"What is machine learning?"
"Can you explain machine learning?"
"Please describe machine learning in simple words."
```

A traditional cache using exact string matching treats these as three different requests, causing unnecessary API costs, added latency, and repeated computation for requests that have effectively already been answered.

This project builds a **semantic caching gateway**: instead of matching text exactly, it converts each request into an embedding and uses vector similarity search to find whether a sufficiently similar request has already been processed — returning the cached response instead of calling the LLM again.

---

## What the Gateway Does

- **Two-stage lookup** — a cheap exact-hash check before ever generating an embedding
- **Canonicalization vs. original request** — the text used for embedding is never the text sent to the LLM, preventing caching logic from silently altering what the model actually receives
- **Tenant + model/version isolation**, filtered *before* similarity ranking, not after — prevents cross-user leakage and stale cross-model responses
- **Request coalescing** — Redis locks and a cache recheck coordinate concurrent identical requests
- **PII-aware cache bypass** — high-risk requests skip caching entirely rather than attempting redaction, which can make distinct users' requests semantically indistinguishable
- **Deterministic reuse checks** — semantic candidates must preserve recognized numbers, units, and negation markers from the original request
- **Threshold evaluation** — the comparison measures the precision and miss-rate tradeoff across cutoffs

---

## Architecture

```mermaid
flowchart TD
    Client --> Gateway[FastAPI gateway]
    Dashboard[Streamlit dashboard] --> Gateway
    Gateway --> PII{PII detected?}
    PII -- Yes --> Bypass[Provider call without caching]
    PII -- No --> Exact[Exact request hash lookup]
    Exact -- Hit --> Response
    Exact -- Miss --> Semantic[Local MiniLM and scoped Qdrant search]
    Semantic --> Reuse{Threshold and reuse guards pass?}
    Reuse -- Yes --> Response
    Reuse -- No --> Lock[Redis single-flight and cache recheck]
    Lock -- Hit after recheck --> Response
    Lock -- Miss --> Providers[OpenRouter or Groq with configured fallback]
    Providers --> Store[Cache eligible primary response]
    Store --> Response
    Bypass --> Response
    Gateway --> Metrics[Request metrics]
    Metrics --> Dashboard
```

Semantic lookup scopes candidates by tenant, provider, model, version, and expiry. The provider receives the original request. See the [PRD](./PRD.md) for the request flow and design rationale.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ |
| API framework | FastAPI |
| LLM providers | OpenRouter (primary), Groq (fallback) |
| Embeddings | `sentence-transformers` — `all-MiniLM-L6-v2` (local, free, no rate limits) |
| Vector database | Qdrant |
| Locking / concurrency | Redis |
| Experiment tracking | MLflow |
| Dashboard | Streamlit |
| Testing | pytest |
| HTTP client | httpx |
| Package/env management | uv |
| Local infrastructure | Qdrant and Redis, runnable with Docker |

---

## Project Status

The local portfolio demo, test suite, and benchmark reports are complete. The demo runs FastAPI and Streamlit through uv with separate Qdrant and Redis containers. One-command Docker Compose packaging is deferred.

---

## Setup

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- Docker for the local Qdrant and Redis containers, or existing instances of both
- A provider key from [OpenRouter](https://openrouter.ai) or [Groq](https://groq.com) for live prompts. Fallback requires both keys.

### Installation

```bash
git clone https://github.com/iamabd55/semantic_caching.git
cd semantic_caching

uv sync --locked
```

### Environment variables

Copy the example file and fill in your keys:

```bash
test -f .env || cp .env.example .env
```

| Variable | Description |
|---|---|
| `OPENROUTER_API_KEY` | API key for OpenRouter (primary LLM provider) |
| `GROQ_API_KEY` | API key for Groq |
| `DEFAULT_PROVIDER` | Provider tried first when `X-Provider` is omitted (default `openrouter`) |
| `FALLBACK_PROVIDER` | Optional second provider, either `openrouter` or `groq` |
| `FALLBACK_MODEL_MAP` | JSON object mapping requested model IDs to fallback model IDs |
| `MODEL_PRICING_USD` | JSON prices by provider and requested model ID, in USD per million input and output tokens |
| `QDRANT_URL` | Qdrant instance URL (default: `http://localhost:6333`) |
| `REDIS_URL` | Redis instance URL (default: `redis://localhost:6379`) |
| `SIMILARITY_THRESHOLD` | Configurable cosine-similarity cutoff for cache hits |

Never commit `.env` — only `.env.example` is tracked.

### Provider fallback

To enable fallback for a model, configure both provider keys and map the requested model ID to the ID supported by the second provider. For example, replace these model IDs with your configured IDs.

```dotenv
DEFAULT_PROVIDER=openrouter
FALLBACK_PROVIDER=groq
FALLBACK_MODEL_MAP='{"primary-model-id":"fallback-model-id"}'
```

The gateway tries the fallback once after a timeout, network failure, quota or capacity error, or temporary upstream failure. Authentication failures and invalid requests return an error directly. Supplying `X-Provider` selects a single provider. Requests with no mapping or an explicit `model_version` use the primary only.

`X-Provider` reports the provider that completed an upstream request. A fallback response skips the cache so subsequent requests can use the primary as soon as it recovers.

---

## Running the System

Start Qdrant and Redis before sending chat requests or running integration tests. If the configured services are already listening, continue to the gateway command. For a fresh Docker setup:

```bash
docker run -d --name semantic-qdrant -p 127.0.0.1:6333:6333 qdrant/qdrant:v1.19.0
docker run -d --name semantic-redis -p 127.0.0.1:6379:6379 redis:7-alpine
```

For existing stopped containers, use `docker start semantic-qdrant semantic-redis`.

In the first terminal, start the gateway:

```bash
uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 8000
```

From another terminal, check the API:

```bash
curl -fsS http://127.0.0.1:8000/health
```

### Streamlit dashboard

In a second terminal, run:

```bash
uv run --locked streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501`. The dashboard reads `http://127.0.0.1:8000/metrics` by default. Set `GATEWAY_URL` in the dashboard terminal to use a different gateway. The Threshold evaluation tab also works when the gateway is offline.

Open the **Prompt playground** tab, pick a provider and model, and click **Send prompt** twice without changing the prompt. The tab shows the response, cache outcome, provider, and round-trip latency. Try a paraphrase to see whether it qualifies for a semantic hit. Each browser session uses a separate demo tenant. Provider credentials stay in the gateway's `.env`, and a cache miss makes a live provider call.

For the same test in a terminal, send the request twice under a fresh demo tenant. This example uses the Groq key configured in `.env`.

```bash
semantic_demo_tenant="dashboard-$(date +%s)"
for attempt in 1 2; do
  curl -fsS -D - -o /dev/null http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' -H 'X-Provider: groq' \
    -H "X-Tenant-ID: $semantic_demo_tenant" \
    -d '{"model":"allam-2-7b","messages":[{"role":"user","content":"Explain cache hits in one sentence."}],"max_tokens":128}' || break
done
curl -fsS http://127.0.0.1:8000/metrics | python3 -m json.tool
```

The response headers should show `X-Cache: MISS` followed by `X-Cache: HIT-EXACT`. The dashboard refreshes automatically.

---

## Running Tests

```bash
uv run --locked pytest -q
```

If you only want the dashboard tests, run `uv run --locked pytest -q tests/test_dashboard.py`. These tests use simulated snapshots and need no live services or keys. The full suite uses local Redis and Qdrant and may download the public MiniLM embedding weights on its first run.

---

## Observability

Every HTTP response carries a generated `X-Request-ID`. The Uvicorn request log emits a JSON record with that ID, the status and latency, and available cache and provider details. Chat logs distinguish the selected provider from the provider that answered and include a fallback flag. Prompts, completions, and credential headers are omitted.

`GET /metrics` returns a JSON snapshot of chat request counts, errors, fallback attempts, exact and semantic hits, misses, and PII bypasses. It includes average request latency by outcome and average timing for embedding calls, Qdrant lookups and writes, and upstream provider attempts. Cache hit rate is `hits / (hits + misses)` and excludes bypassed requests and requests that never reached a cache decision.

The metrics are local to one gateway process and reset on restart. P50 and P95 use up to 1,024 recent samples per series. Earlier cache entries without provider metadata warm again under provider-scoped caching. Polling `/metrics` and `/health` does not increment chat request counts.

---

## Cost Analysis

`GET /metrics` includes `cost_savings`. Each successful exact or semantic hit counts as one upstream call avoided. The estimated token savings come from the input and output usage recorded with the cached response. For a semantic hit, that usage is a proxy for what the new request might have consumed.

To enable dollar estimates, set `MODEL_PRICING_USD` in `.env`. Replace both placeholders with the rates that apply to your provider account. The inner key is the model ID in your request, including any pricing suffix. Leave variable-price routes unconfigured if you do not have a representative rate.

```dotenv
MODEL_PRICING_USD='{"groq":{"openai/gpt-oss-20b":{"prompt_price_per_m":"INPUT_RATE","completion_price_per_m":"OUTPUT_RATE"}}}'
```

Use your applicable rates from [Groq's model pricing](https://console.groq.com/docs/models) or [OpenRouter's model catalog](https://openrouter.ai/models/). Estimates multiply each token count by its corresponding rate per million tokens. They exclude account-specific discounts, fees, and other billing adjustments.

The snapshot includes how many hits had reported usage and how many could be priced. A dollar estimate covers only priced hits and is `null` until there is at least one. Older entries without provider metadata can still contribute to usage estimates. Explicit zero rates count as priced.

---

## Running Evaluation

The [guard evaluation](./evaluation/reuse_guard_report.md#reproduce) documents the final before-and-after comparison and cutoff sweep. The [live benchmark](./benchmarks/live_comparison_report.md#independent-live-support-run) includes the provider replay command.

Run the original 108-pair MiniLM and polarity evaluation with:

```bash
uv run --locked python -m evaluation.evaluate_thresholds
```

---

## MLflow

Experiment tracking is integrated to make all threshold sweeps fully reproducible and auditable.

Start the MLflow UI:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open `http://127.0.0.1:5000` in your browser.

Every threshold-sweep run in experiment `semantic-cache-threshold-evaluation` logs:
- **Parameters**: `threshold`, `embedding_model`, `dataset_version`, `use_polarity_guard`
- **Metrics**: `precision`, `recall`, `f1`, `hit_rate`, `average_latency`, `accuracy`, `tp`, `fp`, `tn`, `fn`
- **Artifacts**: Per-category confusion matrix breakdown (`category_breakdown.json`)

---

## Benchmark Results

### Offline cache correctness

The fresh 36-pair set contains 18 reusable and 18 non-reusable pairs. It was authored before implementing the guard and kept separate from the 148 development pairs. The gateway cutoff is 0.85 in the table.

| System | False-positive rate | Miss rate | Lookup P50 | Lookup P95 |
|---|---:|---:|---:|---:|
| Gateway before guard | 83.3% (15/18) | 11.1% (2/18) | 7.59 ms | 12.12 ms |
| Gateway with guard | 11.1% (2/18) | 11.1% (2/18) | 8.13 ms | 11.50 ms |
| GPTCache distance | 100.0% (18/18) | 0.0% (0/18) | 12.57 ms | 16.37 ms |
| GPTCache ONNX | 38.9% (7/18) | 55.6% (10/18) | 31.32 ms | 48.15 ms |

On the 148 development pairs, the guard reduced false hits from 23 to 16, with one additional miss. On the fresh set it reduced false hits from 15 to 2, with no additional misses. Both remaining fresh false hits involve scope changes. The pre-guard gateway and ONNX disagreed on 46 development pairs despite identical aggregate error counts. [Before/after results and failure examples](./evaluation/reuse_guard_report.md) · [All 46 disagreements](./evaluation/gateway_onnx_disagreements.md)

### Precision-first operating point

A 0.99 cosine cutoff was the only tested point that met the 85% precision floor on development data. It kept only one correct development hit and two correct fresh hits. The runtime default is 0.85.

| Cosine cutoff | Development precision | Development miss rate | Fresh precision | Fresh miss rate |
|---:|---:|---:|---:|---:|
| 0.75 | 62.9% | 40.0% | 84.2% | 11.1% |
| 0.85 | 60.0% | 63.1% | 88.9% | 11.1% |
| 0.95 | 41.7% | 92.3% | 87.5% | 61.1% |
| 0.99 | 100.0% | 98.5% | 100.0% | 88.9% |

The [full sweep](./evaluation/reuse_guard_report.md#threshold-sweep) includes all nine tested cutoffs. The [original comparison](./evaluation/cache_comparison_report.md) describes the baseline configuration and the matched-cosine test.

### Independent live Groq run

This run predates the constraint guard. Ten support requests per mode, using `allam-2-7b` and one actual Groq call per miss. All 34 provider calls reported usage.

| Mode | Actual upstream calls | Reported tokens | Wrong reuses | P95 |
|---|---:|---:|---:|---:|
| No cache | 10 | 1,374 | 0 | 655.5 ms |
| Exact only | 9 | 1,231 | 0 | 975.8 ms |
| Gateway | 8 | 1,084 | 0 | 799.9 ms |
| GPTCache distance | 7 | 940 | 1 | 595.2 ms |

The gateway avoided two upstream calls versus no cache and one versus exact-only. Groq reported 21.1% fewer tokens than no cache. P95 was higher for the gateway in this run. The token result describes observed usage on this workload. [Live benchmark, reproduction commands, and raw results](./benchmarks/live_comparison_report.md#independent-live-support-run)

The original [threshold sweep](./evaluation/threshold_evaluation_report.md) remains available for reference.

---

## Known Limitations

- **Benchmark scope.** Pair trials each start with one seeded candidate and measure in-process lookup. The live workload also runs in process. These timings exclude FastAPI, Redis locking, and remote Qdrant network overhead. The results describe this labeled set and ten-request support workload.
- **Wrong answers can still be reused.** The guard recognizes a fixed vocabulary and compares token order. Scope changes, negation attached to a different subject, and unsupported numeric expressions can still produce false hits. Use the reported false-positive rates when interpreting the call and token savings.
- **Existing cache entries.** Vectors written before the guard lack an original-text signature and are skipped on semantic lookup. Exact reuse still works when an exact entry is present.
- **Semantic match ≠ response correctness or freshness.** Two requests can be judged semantically equivalent by the embedding model while the *correct* answer has since changed (e.g. "What's the weather in Lahore?" asked a day apart). Time-sensitive queries can reuse stale answers within the cache TTL.
- **Bi-encoder polarity blindness & heuristic post-filter.** Dense bi-encoder embeddings (`all-MiniLM-L6-v2`) embed opposing polarities (e.g. "good" vs "bad", or negated queries) very close together (~0.94 cosine similarity) due to shared vocabulary. We implemented a lightweight post-filter (`has_polarity_conflict`) checking common negation words and an explicit list of ~17 domain antonym pairs. This is a narrow patch for known cases found during testing, not comprehensive negation handling.
- **PII detection is a lightweight regex/pattern check, not a guarantee.** High-risk requests bypass the cache entirely rather than attempting redaction, since redaction can make distinct users' requests semantically indistinguishable to the embedding model (e.g. two different names both becoming `[PERSON]`) — but the detector itself is not claimed to catch every case.
- **No encryption at rest is implemented** for cached request/response data in this version. A production deployment should use a managed Qdrant/Redis instance with encryption at rest enabled.
- **Tenant identity is trusted at the gateway boundary.** Local callers supply `X-Tenant-ID`. A production deployment must derive or overwrite that header at an authenticated boundary.
- **No circuit breaker** on provider failures in v1. Eligible requests can try the configured secondary provider once.

---

## Portfolio Summary

Built a FastAPI gateway with exact and guarded semantic caching, local embeddings, Qdrant, Redis request coordination, and a Streamlit demo. On 36 fresh challenge pairs, the guard reduced incorrect reuses from 15 to 2 and kept all 16 valid hits the gateway had accepted before the change.

---

## Project Documents

- [`PRD.md`](./PRD.md) — full product requirements, phase-by-phase build plan, and design rationale
- [`AGENTS.md`](./AGENTS.md) — instructions and constraints for AI coding agents working on this repository

---

## License

MIT
