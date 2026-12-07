# Deterministic cache reuse guard

The gateway extracts and compares ordered numeric values, recognized units, and negation markers from the original messages before semantic reuse. Keeping a signature from the original text retains distinctions lost during canonicalization, such as signs and byte/bit unit case. The existing exact lookup remains available. Legacy Qdrant entries have no signature and are ineligible for semantic reuse until a fresh response is cached for the request.

The original 148 pairs are development data because their failures informed the change. The [36 fresh pairs](./dataset/reuse_guard_fresh.json) were written and labeled before the guard implementation and frozen before any scoring. They have 18 positives and 18 negatives and deliberately concentrate on quantity, units, negation, scope, and paraphrases. They are a purpose-built check of this change, with no independent labeling or claim of production representativeness.

## Results at the existing 0.85 gateway cutoff

### Fresh 36 pairs

| System | False-positive rate | Miss rate | Lookup P50 | Lookup P95 |
|---|---:|---:|---:|---:|
| Gateway before guard | 83.3% (15/18) | 11.1% (2/18) | 7.59 ms | 12.12 ms |
| Gateway with guard | 11.1% (2/18) | 11.1% (2/18) | 8.13 ms | 11.50 ms |
| GPTCache distance | 100.0% (18/18) | 0.0% (0/18) | 12.57 ms | 16.37 ms |
| GPTCache ONNX | 38.9% (7/18) | 55.6% (10/18) | 31.32 ms | 48.15 ms |

The guard blocked all ten fresh quantity and unit changes and all six old PolarityCheck quantity/unit false hits. Two fresh scope changes still passed (`fresh_16` and `fresh_18`). Their extracted tokens stayed the same even though an inspection changed from before to after, or the manager and reviewer switched roles. The original development set also retained negation and modality errors. The guard suppressed one previously correct development hit (`HO-ctl-07`), and the fresh set retained the same two misses.

### Development 148 pairs

| System | False-positive rate | Miss rate | Lookup P50 | Lookup P95 |
|---|---:|---:|---:|---:|
| Gateway before guard | 27.7% (23/83) | 61.5% (40/65) | 7.30 ms | 9.39 ms |
| Gateway with guard | 19.3% (16/83) | 63.1% (41/65) | 7.40 ms | 10.51 ms |
| GPTCache distance | 81.9% (68/83) | 6.2% (4/65) | 11.93 ms | 14.58 ms |
| GPTCache ONNX | 27.7% (23/83) | 61.5% (40/65) | 26.25 ms | 39.19 ms |

The equal pre-guard gateway and ONNX error counts came from 46 distinct disagreements. [Full original disagreement list](./gateway_onnx_disagreements.md)

## Threshold sweep

A precision-first candidate was selected on development data using the project's existing 85% minimum precision and choosing the highest recall among qualifying cutoffs. The only qualifying sampled cutoff was **0.99**, with one accepted hit out of 65 reusable development pairs and zero false hits. At this cutoff, the fresh set had two correct hits, zero false hits, and 16 misses. Its 100% observed precision has a denominator of two. The runtime default remains 0.85.

| Cosine cutoff | Development precision | Development miss rate | Fresh precision | Fresh miss rate |
|---:|---:|---:|---:|---:|
| 0.70 | 62.9% | 32.3% | 84.2% | 11.1% |
| 0.75 | 62.9% | 40.0% | 84.2% | 11.1% |
| 0.80 | 59.6% | 52.3% | 84.2% | 11.1% |
| 0.85 | 60.0% | 63.1% | 88.9% | 11.1% |
| 0.90 | 51.7% | 76.9% | 87.5% | 22.2% |
| 0.93 | 38.9% | 89.2% | 83.3% | 44.4% |
| 0.95 | 41.7% | 92.3% | 87.5% | 61.1% |
| 0.97 | 40.0% | 96.9% | 83.3% | 72.2% |
| 0.99 | 100.0% | 98.5% | 100.0% | 88.9% |

## Reproduce

Set up the same pinned GPTCache checkout, FAISS, and ONNX Runtime as in the [original comparison](./cache_comparison_report.md#reproduce). Add `--guard-study` to the comparison command:

```bash
PYTHONPATH="$baseline_dir/GPTCache:$baseline_dir/deps" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  uv run --locked python -m evaluation.compare_caches --guard-study \
  --output /tmp/reuse_guard_results.json
```

The measured run used two logical CPUs on the same Intel i7-1165G7 hardware as the original run. The before and after variants use the same embedding model, Qdrant, and thresholds. Each pair starts with one candidate. Warm lookup durations exclude priming, FastAPI, Redis, and upstream calls. The sweep reuses scores only for candidates that cleared every gateway guard at the minimum possible cosine cutoff, and checks the 0.85 result against the normal gateway lookup.

[Raw per-pair results, dataset hashes, and sweep](./reuse_guard_results.json)
