# Three-way cache comparison

## Results

148 pairs include 83 non-reusable and 65 reusable cases. The run used two logical CPUs on an Intel i7-1165G7, with model weights cached and CPU-only execution.

| System | False-positive rate | Miss rate | P50 | P95 |
|---|---:|---:|---:|---:|
| Gateway | 27.7% (23/83) | 61.5% (40/65) | 10.68 ms | 13.13 ms |
| GPTCache distance | 81.9% (68/83) | 6.2% (4/65) | 17.30 ms | 20.93 ms |
| GPTCache ONNX | 27.7% (23/83) | 61.5% (40/65) | 34.55 ms | 56.94 ms |

### By dataset

**Original 108 pairs**

| System | False-positive rate | Miss rate |
|---|---:|---:|
| Gateway | 1.9% (1/53) | 58.2% (32/55) |
| GPTCache distance | 71.7% (38/53) | 7.3% (4/55) |
| GPTCache ONNX | 15.1% (8/53) | 61.8% (34/55) |

**PolarityCheck held-out 40 pairs**

| System | False-positive rate | Miss rate |
|---|---:|---:|
| Gateway | 73.3% (22/30) | 80.0% (8/10) |
| GPTCache distance | 100.0% (30/30) | 0.0% (0/10) |
| GPTCache ONNX | 50.0% (15/30) | 60.0% (6/10) |

At the matched 0.85 cosine cutoff, the distance baseline produced **40/83 false positives (48.2%)** and **34/65 misses (52.3%)**. The gateway produced 17 fewer false positives and six more misses at that cutoff. The ONNX model tied the gateway in aggregate counts while rejecting seven more of the held-out negatives.

### Where the gateway loses

- `HO-qty-01` changes a numerical cutoff from 45 to 54. The gateway accepted it at cosine 0.99747. ONNX rejected it at 0.00174. The gateway hit all six held-out quantity/unit changes.
- `HO-neg-05` reverses the power state of a link. Gateway and distance both hit. ONNX rejected it. The gateway also hit five of the six scope inversions.
- `pair_001` rephrases a machine learning definition. Its cosine of 0.78421 missed the gateway cutoff, while both GPTCache configurations hit. The gateway missed 36 reusable pairs that default distance accepted.
- `pair_091` asks why sleep is good versus bad for health. The gateway blocked it even though the cosine was 0.93933. Both GPTCache evaluators accepted it.

[Machine-readable scores and timings](./cache_comparison_results.json) include every pair, including disagreements and correct rejections.

## Method

The evaluation combines the original 108 cache pairs with [40 held-out PolarityCheck pairs](./dataset/POLARITYCHECK.md). Each trial inserts only the first request and looks up the second request. Each system receives the same pairs in the same direction, with system order rotated across pairs. The labels represent whether a cached response should be reusable. The tests use placeholder responses to isolate routing decisions.

The gateway uses its existing exact lookup, short-prompt guard, polarity guard, and in-memory Qdrant. Both GPTCache modes use the native cache API with SQLite and FAISS. All vector retrieval uses the same CPU MiniLM embeddings, with the same canonicalization. The ONNX evaluator then uses its own ALBERT checkpoint on the original text to score the retrieved pair. With one seeded candidate per trial, retrieval does not hide cases before they reach the baseline evaluator.

The gateway cosine cutoff is 0.85. Both GPTCache modes use the default configuration threshold of 0.80. With unit-normalized vectors and the default `SearchDistanceEvaluation(max_distance=4)`, that configuration corresponds to a cosine cutoff of 0.60. The report also reapplies a 0.85 cosine cutoff to the recorded distance scores so the policy comparison can be made at a matched cutoff.

False-positive rate is incorrect hits divided by non-reusable pairs. Miss rate is missed hits divided by reusable pairs. P50 and P95 are warm lookup durations, including query embedding, local storage lookup, and decision logic. They exclude model startup, cache priming, FastAPI, Redis, and upstream provider calls. This small labeled set describes the evaluated configurations and does not measure production traffic or generated answer quality.

## Reproduce

Use a separate temporary directory for the pinned baseline and its CPU-only dependencies.

```bash
uv sync --locked
baseline_dir="$(mktemp -d)"
git clone https://github.com/zilliztech/GPTCache.git "$baseline_dir/GPTCache"
git -C "$baseline_dir/GPTCache" checkout --detach a74ac654473f7bf4109118e8576945161616e17a
uv pip install --target "$baseline_dir/deps" --no-deps 'faiss-cpu==1.13.2' 'onnxruntime==1.23.2'
PYTHONPATH="$baseline_dir/GPTCache:$baseline_dir/deps" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  uv run --locked python -m evaluation.compare_caches --output /tmp/cache_comparison_results.json
```

On Transformers 5, the runner adapts GPTCache's legacy `encode_plus` call to the current paired-tokenization API. It leaves the model and threshold intact and fails the run if ONNX inference raises. The first run downloads MiniLM, the ALBERT tokenizer, and the ONNX checkpoint if they are missing. The observed Hugging Face revisions were [MiniLM 1110a24](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41), [ALBERT tokenizer 8e2f239](https://huggingface.co/albert/albert-base-v2/tree/8e2f239c5f8a2c0f253781ca60135db913e5c80c), and [GPTCache ONNX 4298cbb](https://huggingface.co/GPTCache/albert-duplicate-onnx/tree/4298cbbdba96523eb34a4c5bbcf5e935848793bc).
