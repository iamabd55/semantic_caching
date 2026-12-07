# Semantic Caching Gateway for LLM APIs

A FastAPI gateway for OpenRouter and Groq that reuses answers across identical requests and eligible paraphrases. Clients send chat requests to `POST /v1/chat/completions` and can inspect the `X-Cache` response header to see how each request was served.

## Architecture

```mermaid
flowchart TD
    Client["Application or Streamlit playground"] --> API["FastAPI gateway"]
    API --> PII{"Sensitive data detected?"}
    PII -->|Yes| Bypass["Call provider and skip cache storage"]
    PII -->|No| Exact{"Exact request hash found?"}
    Exact -->|Yes| Hit["Return cached answer"]
    Exact -->|No| Search["Embed normalized text locally with MiniLM<br/>Search eligible candidates in Qdrant"]
    Search --> Match{"Similarity and reuse checks pass?"}
    Match -->|Yes| Hit
    Match -->|No| Lock["Acquire Redis lock and recheck cache"]
    Lock -->|Hit| Hit
    Lock -->|Miss| Provider["Send original request to OpenRouter or Groq"]
    Provider -->|Primary succeeds| Store["Cache and return answer"]
    Provider -->|Eligible failure| Fallback["Try configured fallback once, if available"]
```

Qdrant filters by tenant, provider, model, version, and expiry before ranking candidates. The default cosine cutoff is **0.85**. Reuse checks compare numbers, recognized units, and negation markers in the original messages. For example, changing a limit from **10 MB** to **10 GB** blocks reuse even when the prompts have a high similarity score. Fallback responses bypass storage.

## Run locally

From the repository root, install the locked dependencies and create a local configuration. You need Python 3.11+, uv, and either Docker or existing Qdrant and Redis services. The embedding model runs on CPU.

```bash
uv sync --locked
test -f .env || cp .env.example .env
```

Set `OPENROUTER_API_KEY` in `.env`, or set `DEFAULT_PROVIDER=groq` and supply `GROQ_API_KEY`. Optional settings include the similarity cutoff, service URLs, fallback provider and model mapping, and prices for estimating savings. [Configuration template](./.env.example)

**Start the services.** On first use, create the containers below. For existing stopped containers, run `docker start semantic-qdrant semantic-redis`.

```bash
docker run -d --name semantic-qdrant -p 127.0.0.1:6333:6333 qdrant/qdrant:v1.19.0
docker run -d --name semantic-redis -p 127.0.0.1:6379:6379 redis:7-alpine
```

**Start the API and dashboard** in separate terminals.

```bash
# Terminal 1
uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```bash
# Terminal 2
uv run --locked streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

Open the **Prompt playground**, select your configured provider and model, and send “Explain how a cache hit reduces latency” twice in the same session. With a cold cache, expect `MISS` followed by `HIT-EXACT`. Try a paraphrase to see whether it qualifies for semantic reuse. [Dashboard](http://127.0.0.1:8501) · [API health](http://127.0.0.1:8000/health) · [Request metrics](http://127.0.0.1:8000/metrics)

## Benchmark results

**Cache correctness.** Each of 36 challenge pairs had one cached answer. For 18 pairs, reuse would give the wrong answer (a false hit). For the other 18, the cached answer was valid and rejecting it counted as a miss. Latencies measure warm CPU lookups with one candidate, excluding HTTP, Redis, and provider calls.

| System | False-hit rate | Miss rate | Lookup p50 | Lookup p95 |
| --- | ---: | ---: | ---: | ---: |
| Gateway before constraint checks | 83.3% | 11.1% | 7.59 ms | 12.12 ms |
| Gateway with constraint checks | 11.1% | 11.1% | 8.13 ms | 11.50 ms |
| GPTCache distance evaluator | 100.0% | 0.0% | 12.57 ms | 16.37 ms |
| GPTCache ONNX evaluator | 38.9% | 55.6% | 31.32 ms | 48.15 ms |

The checks reduced false hits from **15 to 2** on the challenge set. Both remaining errors involved scope changes. On the broader 148-pair development set, false hits fell from 23 to 16, but misses rose from 40 to 41. [Evaluation and threshold sweep](./evaluation/reuse_guard_report.md) · [GPTCache baseline configuration](./evaluation/cache_comparison_report.md)

**Live provider replay.** On ten support requests, the gateway made **8 Groq calls** and used **1,084 reported tokens**, compared with **10 calls** and **1,374 tokens** without caching. End-to-end workload p95 increased from **655.5 ms to 799.9 ms** in this in-process replay. The run predates the constraint checks. [Live benchmark and reproduction commands](./benchmarks/live_comparison_report.md#independent-live-support-run)

## Tests and evaluation

Run the full suite with Qdrant and Redis available. The first run may download the MiniLM weights.

```bash
uv run --locked pytest -q
```

Run the original 108-pair threshold sweep and inspect its metrics in MLflow. The separate GPTCache comparison requires additional baseline dependencies. [Comparison setup and command](./evaluation/reuse_guard_report.md#reproduce)

```bash
uv run --locked python -m evaluation.evaluate_thresholds
uv run --locked mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Limitations

- **Meaning and freshness.** A scope or role change can pass the reuse checks. A valid match can also return an outdated answer within the cache TTL.
- **Privacy and isolation.** PII bypass uses pattern matching and can miss sensitive data. Deployments must authenticate callers and set the trusted tenant ID at the gateway boundary. Cached payloads require storage-level protection.
- **Deployment scope.** The exact cache and request metrics are local to each gateway process. Dollar savings are estimates based on configured model prices and reported token usage.

## License

MIT
