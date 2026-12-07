"""Compare the gateway cache with both native GPTCache evaluators on isolated pairs."""

import argparse
import asyncio
import atexit
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from app.api.schemas import ChatCompletionRequest, ChatCompletionResponse
from app.cache.canonicalization import canonicalize_text
from app.cache.exact_cache import InMemoryExactCache
from app.cache.semantic_cache import SemanticCache
from app.core.statistics import calculate_percentile
from app.db.qdrant import QdrantService
from app.embeddings.service import get_embedding_service

DATA_DIR = Path(__file__).with_name("dataset")
DATASETS = (DATA_DIR / "cache_eval.json", DATA_DIR / "polaritycheck_heldout.json")
FRESH_DATASET = DATA_DIR / "reuse_guard_fresh.json"
GATEWAY_THRESHOLD = 0.85
SYSTEMS = ("gateway", "gptcache_distance", "gptcache_onnx")
SWEEP_CUTOFFS = (0.70, 0.75, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99)


class GatewayBeforeConstraints(SemanticCache):
    """Use the original gateway decision policy for the before/after experiment."""

    def _has_matching_constraints(self, request: ChatCompletionRequest, payload: dict) -> bool:
        return True


class ObservedEvaluation:
    """Capture the native evaluator score before GPTCache applies its threshold."""

    def __init__(self, evaluator):
        self.evaluator = evaluator
        self.score = None

    def range(self):
        return self.evaluator.range()

    def evaluation(self, *args, **kwargs):
        score = float(self.evaluator.evaluation(*args, **kwargs))
        self.score = score
        return score


class PairTokenizer:
    """Expose the legacy encode_plus call GPTCache expects on Transformers 5."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.pad_token_id = tokenizer.pad_token_id

    def encode_plus(self, text, text_pair, **kwargs):
        return self.tokenizer(text, text_pair=text_pair, return_token_type_ids=True, **kwargs)


def summarize(rows: list[dict]) -> dict:
    counts = Counter((row["expected_match"], row["hit"]) for row in rows)
    tp, fp = counts[True, True], counts[False, True]
    tn, fn = counts[False, False], counts[True, False]
    times = sorted(row["latency_ms"] for row in rows)

    def ratio(numerator: int, denominator: int) -> float | None:
        return numerator / denominator if denominator else None

    return {
        "fp": fp, "tn": tn, "fn": fn, "tp": tp,
        "false_positive_rate": ratio(fp, fp + tn),
        "miss_rate": ratio(fn, fn + tp),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "p50_ms": calculate_percentile(times, 50),
        "p95_ms": calculate_percentile(times, 95),
    }


def threshold_sweep(rows: list[dict]) -> list[dict]:
    sweep = []
    for cutoff in SWEEP_CUTOFFS:
        results = [
            {**row, "hit": row["eligible_score"] is not None and row["eligible_score"] >= cutoff}
            for row in rows
        ]
        metrics = summarize(results)
        sweep.append({
            "cutoff": cutoff,
            **{name: value for name, value in metrics.items() if name not in {"p50_ms", "p95_ms"}},
        })
    return sweep


async def compare(guard_study: bool = False) -> dict:
    import numpy as np
    from gptcache import Cache, Config
    from gptcache.adapter.api import get, put
    from gptcache.manager import manager_factory
    from gptcache.processor.pre import get_prompt
    from gptcache.similarity_evaluation import OnnxModelEvaluation, SearchDistanceEvaluation

    embeddings = get_embedding_service()
    dimension = embeddings.model.get_embedding_dimension()
    onnx = OnnxModelEvaluation()
    if not hasattr(onnx.tokenizer, "encode_plus"):
        onnx.tokenizer = PairTokenizer(onnx.tokenizer)
    # GPTCache maps inference exceptions to a zero score. Track any such error
    # so an execution failure cannot silently count as a correct rejection.
    original_inference = onnx.inference
    inference_errors = []

    def checked_inference(*args, **kwargs):
        try:
            return original_inference(*args, **kwargs)
        except Exception as exc:
            inference_errors.append(exc)
            raise

    onnx.inference = checked_inference
    warm_score = onnx.inference("what is a relational database", ["explain relational databases"])
    if not np.isfinite(warm_score):
        raise RuntimeError("ONNX warmup did not return a finite score")
    default_threshold = Config().similarity_threshold
    evaluators = {
        "gptcache_distance": ObservedEvaluation(SearchDistanceEvaluation()),
        "gptcache_onnx": ObservedEvaluation(onnx),
    }
    datasets = (*DATASETS, FRESH_DATASET) if guard_study else DATASETS
    systems = (*SYSTEMS, "gateway_guarded") if guard_study else SYSTEMS
    pairs = [(path.stem, pair) for path in datasets for pair in json.loads(path.read_text())]
    embeddings.embed("what is a relational database")
    storage = TemporaryDirectory(prefix="pair-cache-eval-")
    atexit.register(storage.cleanup)

    def encode(text: str, **_kwargs: object) -> np.ndarray:
        return np.asarray(embeddings.embed(canonicalize_text(text)), dtype=np.float32)

    def request(text: str) -> ChatCompletionRequest:
        return ChatCompletionRequest(model="pair-evaluation", messages=[{"content": text}])

    rows = {system: [] for system in systems}
    for index, (source, pair) in enumerate(pairs):
        seed, probe = pair["query_a"], pair["query_b"]
        seed_request, probe_request = request(seed), request(probe)
        answer = ChatCompletionResponse(
            id=pair["id"], model=seed_request.model, choices=[{"message": {"content": pair["id"]}}]
        )

        for offset in range(len(systems)):
            system = systems[(index + offset) % len(systems)]
            eligible_score = None
            if system in {"gateway", "gateway_guarded"}:
                qdrant = QdrantService(location=":memory:")
                try:
                    engine = GatewayBeforeConstraints if system == "gateway" else SemanticCache
                    cache = engine(InMemoryExactCache(), embeddings, qdrant, GATEWAY_THRESHOLD)
                    await cache.store(seed_request, answer)
                    started = perf_counter()
                    result = await cache.lookup(probe_request)
                    latency = (perf_counter() - started) * 1000
                    hit, score = result.hit, result.similarity_score
                    if system == "gateway_guarded":
                        cache.threshold = -1.0
                        eligible = await cache.lookup(probe_request)
                        if eligible.hit:
                            eligible_score = eligible.similarity_score
                        expected_hit = eligible_score is not None and eligible_score >= GATEWAY_THRESHOLD
                        if hit != expected_hit:
                            raise RuntimeError(f"Threshold sweep disagrees with lookup on {pair['id']}")
                finally:
                    qdrant.client.close()
            else:
                evaluator = evaluators[system]
                native_cache = Cache()
                native_cache.init(
                    pre_embedding_func=get_prompt,
                    embedding_func=encode,
                    data_manager=manager_factory(
                        "sqlite,faiss", data_dir=str(Path(storage.name) / f"{index}-{system}"),
                        vector_params={"dimension": dimension},
                    ),
                    similarity_evaluation=evaluator,
                    config=Config(enable_token_counter=False),
                )
                put(seed, pair["id"], cache_obj=native_cache)
                evaluator.score = None
                started = perf_counter()
                hit = get(probe, cache_obj=native_cache, top_k=1) is not None
                latency = (perf_counter() - started) * 1000
                if inference_errors:
                    raise RuntimeError(f"ONNX inference failed on {pair['id']}") from inference_errors[0]
                score = evaluator.score
                if score is None or not np.isfinite(score):
                    raise RuntimeError(f"{system} did not score pair {pair['id']}")

            rows[system].append({
                "id": pair["id"], "source": source, "category": pair["category"],
                "expected_match": pair["expected_match"], "hit": hit, "score": score,
                "latency_ms": round(latency, 5),
                **({"eligible_score": eligible_score} if system == "gateway_guarded" else {}),
            })

    # Native distance uses score = 4 - squared L2. For normalized vectors,
    # cosine is (score - 2) / 2. Reapply the gateway cutoff to isolate policy effects.
    matched = [
        {**row, "hit": (row["score"] - 2) / 2 >= GATEWAY_THRESHOLD}
        for row in rows["gptcache_distance"]
    ]
    result = {
        "embedding_model": embeddings.model_name,
        "onnx_model": onnx.model,
        "thresholds": {"gateway_cosine": GATEWAY_THRESHOLD, "gptcache_config": default_threshold},
        "dataset_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in datasets},
        "summary": {system: summarize(samples) for system, samples in rows.items()},
        "by_source": {
            path.stem: {
                system: summarize([row for row in samples if row["source"] == path.stem])
                for system, samples in rows.items()
            }
            for path in datasets
        },
        "distance_at_matched_cosine": {
            key: value for key, value in summarize(matched).items()
            if key not in {"p50_ms", "p95_ms"}
        },
        "rows": rows,
    }
    if guard_study:
        guarded = rows["gateway_guarded"]
        development = [row for row in guarded if row["source"] != FRESH_DATASET.stem]
        fresh = [row for row in guarded if row["source"] == FRESH_DATASET.stem]
        result["development_sweep"] = threshold_sweep(development)
        result["fresh_sweep"] = threshold_sweep(fresh)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--guard-study", action="store_true", help="Include guarded gateway and fresh pairs")
    args = parser.parse_args()
    result = asyncio.run(compare(guard_study=args.guard_study))
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
