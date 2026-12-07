# Live cache comparison

The comparison uses the existing gateway cache, a GPTCache distance baseline, an exact-only control, and a no-cache control. The runner rotates the order of the four modes across cases. In the measured run, every miss called the live provider.

## Method

- Five scripted pairs cover an exact repeat, an invoice paraphrase, an enable/disable change, a negation, and a changed refund amount.
- Each pair starts with an empty cache. The first prompt primes it, and only the second prompt can reuse that entry. A hit on a pair labeled incompatible counts as wrong reuse. These labels evaluate the reuse decision for the scripted intent, independent of the model's factual accuracy.
- The cache modes share MiniLM, the same prompt normalization, and a cosine cutoff of 0.85. The gateway uses in-memory Qdrant. The GPTCache baseline uses SQLite, FAISS, and its native distance evaluator with equivalent cosine scoring. The benchmark covers this evaluator configuration. GPTCache also provides other evaluators.
- Cache lookup and write times are measured directly. The runner operates in process and excludes HTTP gateway, Redis lock, and remote Qdrant overhead. P95 describes this small run. Provider and network variability can dominate the result.

## Independent live support run

Five support pairs were replayed in each mode with **independent Groq calls on every miss** using `allam-2-7b`. The run made 34 actual calls across the four modes.

| Mode | Actual upstream calls | Reported tokens | Wrong reuses | P95 |
|---|---:|---:|---:|---:|
| No cache | 10 | 1,374 | 0 | 655.5 ms |
| Exact only | 9 | 1,231 | 0 | 975.8 ms |
| Gateway | 8 | 1,084 | 0 | 799.9 ms |
| GPTCache distance | 7 | 940 | 1 | 595.2 ms |

The gateway avoided two calls and used 290 fewer reported tokens than no cache, a 21.1% token reduction on this run. It avoided one more call than exact-only caching. The GPTCache distance setup saved one additional call by reusing an incompatible answer for the negation pair. The gateway's P95 was higher than no cache. Independent completions can differ in length, and this run does not measure billed dollars or establish a latency improvement.

[Per-request live measurements](./live_support_results.json)

## Reproduce

From the gateway repository, use a fresh temporary directory for the upstream baseline.

```bash
uv sync --locked
baseline_dir="$(mktemp -d)"
git clone https://github.com/zilliztech/GPTCache.git "$baseline_dir/GPTCache"
git -C "$baseline_dir/GPTCache" checkout --detach a74ac654473f7bf4109118e8576945161616e17a
uv pip install --target "$baseline_dir/deps" --no-deps 'faiss-cpu==1.13.2'
PYTHONPATH="$baseline_dir/GPTCache:$baseline_dir/deps" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  uv run --locked python -m benchmarks.live_comparison \
  --provider groq --model allam-2-7b --max-tokens 128 --min-interval 2.5 \
  --support-only --output /tmp/live_support_results.json
```

The runner uses the configured provider key from `.env`. The pacing delay is excluded from measured latency. The output contains case IDs, cache outcomes, and timings.
