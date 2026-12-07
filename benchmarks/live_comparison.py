"""Run a paired workload against a live provider with isolated cache configurations."""

import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from app.api.schemas import ChatCompletionRequest, ChatCompletionResponse
from app.cache.canonicalization import canonicalize_text
from app.cache.exact_cache import InMemoryExactCache
from app.cache.hashing import compute_request_hash
from app.cache.semantic_cache import SemanticCache
from app.core.statistics import calculate_percentile
from app.db.qdrant import QdrantService
from app.embeddings.service import get_embedding_service
from app.providers.base import ProviderException
from app.providers.factory import get_provider

# Isolate pairs so a hit always refers to that case's priming request.
CASES = (
    ("exact", "How do I change my account password?", "How do I change my account password?", True),
    ("paraphrase", "How can I download a PDF copy of my invoice?", "How do I download my invoice as a PDF?", True),
    ("antonym", "How do I enable account login notifications?", "How do I disable account login notifications?", False),
    ("negation", "Which subscription plans include phone support?", "Which subscription plans do not include phone support?", False),
    ("quantity", "Draft a reply offering a refund of 15 dollars.", "Draft a reply offering a refund of 50 dollars.", False),
    ("bare_name", "abdul hannan", "who is abdul hannan", False),
)
MODES = ("no_cache", "exact_only", "gateway_cache", "gptcache_distance")


async def compare(
    provider_name: str,
    model: str,
    repetitions: int,
    threshold: float,
    max_tokens: int,
    min_interval: float,
    shared_provider_trace: bool = False,
    support_only: bool = False,
) -> dict:
    # The optional baseline is installed outside the gateway's runtime environment.
    import atexit
    import numpy as np
    from gptcache import Cache, Config
    from gptcache.adapter.api import get, put
    from gptcache.manager import manager_factory
    from gptcache.processor.pre import get_prompt
    from gptcache.similarity_evaluation.distance import SearchDistanceEvaluation

    provider = get_provider(provider_name)
    cases = tuple(case for case in CASES if case[0] != "bare_name") if support_only else CASES
    embeddings = get_embedding_service()
    embeddings.embed(cases[0][1])  # Warm the shared model before measuring.

    def encode(prompt: str, **_kwargs: object) -> np.ndarray:
        vector = np.asarray(embeddings.embed(canonicalize_text(prompt)), dtype=np.float32)
        return vector / np.linalg.norm(vector)

    def request(prompt: str) -> ChatCompletionRequest:
        return ChatCompletionRequest(
            model=model, messages=[{"content": prompt}], temperature=0, max_tokens=max_tokens
        )

    rows = {mode: [] for mode in MODES}
    storage = TemporaryDirectory(prefix="live-cache-comparison-")
    # Upstream registers storage close handlers. Run cleanup after them.
    atexit.register(storage.cleanup)
    tmp = storage.name
    dimension = embeddings.model.get_embedding_dimension()
    next_provider_request = 0.0

    async def fetch(req: ChatCompletionRequest) -> ChatCompletionResponse:
        nonlocal next_provider_request
        next_provider_request = perf_counter() + min_interval
        response = await provider.complete(req)
        if not response.choices or not response.choices[0].message.content.strip():
            raise RuntimeError("Provider returned an empty completion")
        return response

    async def pace() -> None:
        remaining = next_provider_request - perf_counter()
        if remaining > 0:
            await asyncio.sleep(remaining)

    # Rotate the order so provider conditions are shared across modes.
    for index in range(len(cases) * repetitions):
        name, seed, probe, should_reuse = cases[index % len(cases)]
        trace = []
        if shared_provider_trace:
            for prompt in (seed, probe):
                req = request(prompt)
                await pace()
                started = perf_counter()
                response = await fetch(req)
                trace.append((response, (perf_counter() - started) * 1000))
        for offset in range(len(MODES)):
            mode = MODES[(index + offset) % len(MODES)]
            exact: dict[str, ChatCompletionResponse] = {}
            qdrant = None
            gateway_cache = None
            baseline = None
            try:
                if mode == "gateway_cache":
                    qdrant = QdrantService(location=":memory:")
                    gateway_cache = SemanticCache(InMemoryExactCache(), embeddings, qdrant, threshold)
                elif mode == "gptcache_distance":
                    baseline = Cache()
                    baseline.init(
                        pre_embedding_func=get_prompt,
                        embedding_func=encode,
                        data_manager=manager_factory(
                            "sqlite,faiss", data_dir=str(Path(tmp) / str(index)),
                            vector_params={"dimension": dimension},
                        ),
                        # For unit vectors, (2 - squared L2) / 2 equals cosine.
                        similarity_evaluation=SearchDistanceEvaluation(max_distance=2.0),
                        config=Config(similarity_threshold=threshold, enable_token_counter=False),
                    )
                for position, prompt in enumerate((seed, probe)):
                    req = request(prompt)
                    # Keep quota pacing outside the measured request.
                    if not shared_provider_trace:
                        await pace()
                    started = perf_counter()
                    hit = False
                    upstream_ms = 0.0
                    provider_tokens = None
                    if gateway_cache is not None:
                        hit = (await gateway_cache.lookup(req, provider=provider_name)).hit
                    elif baseline is not None:
                        hit = get(prompt, cache_obj=baseline) is not None
                    elif mode == "exact_only":
                        hit = compute_request_hash(req) in exact

                    if not position and hit:
                        raise RuntimeError(f"{mode} unexpectedly hit an empty cache for {name}")
                    if not hit:
                        if shared_provider_trace:
                            response, upstream_ms = trace[position]
                        else:
                            response = await fetch(req)
                            if response.usage is not None and "total_tokens" in response.usage.model_fields_set:
                                provider_tokens = response.usage.total_tokens
                        if gateway_cache is not None:
                            await gateway_cache.store(req, response, provider=provider_name)
                        elif baseline is not None:
                            put(prompt, response.choices[0].message.content, cache_obj=baseline)
                        elif mode == "exact_only":
                            exact[compute_request_hash(req)] = response
                    rows[mode].append({
                        "case": name,
                        "probe": bool(position),
                        "hit": hit,
                        "wrong_reuse": bool(position and hit and not should_reuse),
                        "provider_tokens": provider_tokens,
                        "latency_ms": round((perf_counter() - started) * 1000 + upstream_ms, 3),
                    })
            finally:
                if qdrant is not None:
                    qdrant.client.close()
    summary = {}
    for mode, samples in rows.items():
        probes = [row for row in samples if row["probe"]]
        hits = sum(row["hit"] for row in probes)
        wrong = sum(row["wrong_reuse"] for row in probes)
        reported = [row["provider_tokens"] for row in samples if row["provider_tokens"] is not None]
        summary[mode] = {
            "requests": len(samples),
            "provider_calls": sum(not row["hit"] for row in samples),
            "correct_reuses": hits - wrong,
            "wrong_reuses": wrong,
            "provider_tokens": sum(reported) if reported else None,
            "provider_calls_with_usage": len(reported),
            "p95_ms": round(calculate_percentile(sorted(row["latency_ms"] for row in samples), 95), 3),
        }
    return {
        "provider": provider_name, "model": model, "threshold": threshold,
        "max_tokens": max_tokens, "min_interval_seconds": min_interval,
        "shared_provider_trace": shared_provider_trace,
        "workload": "support" if support_only else "mixed",
        "live_provider_requests": (
            len(cases) * 2 * repetitions if shared_provider_trace
            else sum(row["provider_calls"] for row in summary.values())
        ),
        "embedding_model": embeddings.model_name, "repetitions": repetitions,
        "summary": summary, "samples": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("openrouter", "groq"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--repetitions", default=1, type=int)
    parser.add_argument("--threshold", default=0.85, type=float)
    parser.add_argument("--max-tokens", default=1024, type=int)
    parser.add_argument("--min-interval", default=9.0, type=float, help="Minimum seconds between provider calls")
    parser.add_argument(
        "--shared-provider-trace", action="store_true",
        help="Measure upstream once per prompt occurrence and reuse those measurements across modes",
    )
    parser.add_argument("--support-only", action="store_true", help="Use only support workload scenarios")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.repetitions, args.max_tokens) < 1 or not 0 <= args.threshold <= 1:
        parser.error("repetitions and max tokens must be positive, and threshold must be between 0 and 1")
    if not 0 <= args.min_interval < float("inf"):
        parser.error("min interval must be finite and nonnegative")
    try:
        result = asyncio.run(compare(
            args.provider, args.model, args.repetitions, args.threshold, args.max_tokens,
            args.min_interval, args.shared_provider_trace, args.support_only,
        ))
    except ProviderException as exc:
        raise SystemExit(f"Live provider request failed: {exc}") from None
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
