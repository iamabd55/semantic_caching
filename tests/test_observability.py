import json
import logging

import httpx
import pytest

from app.api.routes import get_llm_provider
from app.api.schemas import ChatCompletionResponse, Choice, ChoiceMessage, Usage
from app.cache.exact_cache import InMemoryExactCache
from app.cache.locking import InMemoryLockManager, get_lock_manager
from app.cache.semantic_cache import SemanticCache, get_semantic_cache
from app.core.config import settings
from app.core.observability import Latency
from app.core.pricing import TokenPricing
from app.db.qdrant import QdrantService
from app.embeddings.service import get_embedding_service
from app.main import app
from app.providers.base import LLMProvider, ProviderUnavailableError
from app.providers.fallback import FallbackProvider


def test_percentiles_use_only_the_bounded_recent_window():
    latency = Latency()
    assert latency.snapshot()["p95_ms"] is None
    latency.add(list(range(1026)))
    assert latency.snapshot() == {
        "count": 1026,
        "average_ms": 512.5,
        "recent_count": 1024,
        "p50_ms": 513.5,
        "p95_ms": 973.85,
    }


class MockProvider(LLMProvider):
    def __init__(self, name, unavailable=False):
        self.name = name
        self.unavailable = unavailable

    async def complete(self, request):
        if self.unavailable:
            raise ProviderUnavailableError("simulated timeout")
        return ChatCompletionResponse(
            id="observability-response",
            model="resolved-model",
            choices=[Choice(message=ChoiceMessage(content="Private completion text"))],
            usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )


@pytest.mark.asyncio
async def test_request_ids_logs_and_metrics_for_cache_outcomes(monkeypatch, caplog):
    cache = SemanticCache(
        InMemoryExactCache(), get_embedding_service(), QdrantService(location=":memory:")
    )
    lock = InMemoryLockManager()
    primary = MockProvider("openrouter")
    fallback = FallbackProvider(
        MockProvider("openrouter", unavailable=True), MockProvider("groq"), {"fallback-model": "mapped-model"}
    )
    monkeypatch.setitem(app.dependency_overrides, get_semantic_cache, lambda: cache)
    monkeypatch.setitem(app.dependency_overrides, get_lock_manager, lambda: lock)
    monkeypatch.setitem(app.dependency_overrides, get_llm_provider, lambda: primary)
    monkeypatch.setitem(
        settings.MODEL_PRICING_USD, "openrouter",
        {"test-model": TokenPricing(prompt_price_per_m=1, completion_price_per_m=2)},
    )
    caplog.set_level(logging.INFO, logger="uvicorn.error.gateway")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        before = (await client.get("/metrics")).json()

        async def complete(content, model="test-model"):
            return await client.post(
                "/v1/chat/completions",
                headers={"X-Tenant-ID": "metrics-test"},
                json={"model": model, "messages": [{"role": "user", "content": content}]},
            )

        miss = await complete("Explain private telemetry in gateways.")
        exact = await complete("Explain private telemetry in gateways.")
        semantic = await complete("  EXPLAIN private telemetry in gateways!! ")
        monkeypatch.setitem(app.dependency_overrides, get_llm_provider, lambda: fallback)
        bypass = await complete("Contact person@example.com", model="fallback-model")
        invalid = await client.post("/v1/chat/completions", json={})
        after = (await client.get("/metrics")).json()

    responses = (miss, exact, semantic, bypass, invalid)
    assert [r.status_code for r in responses] == [200, 200, 200, 200, 422]
    assert [r.headers.get("X-Cache") for r in responses] == ["MISS", "HIT-EXACT", "HIT-SEMANTIC", "BYPASS-PII", None]
    ids = [r.headers["X-Request-ID"] for r in responses]
    assert len(set(ids)) == len(responses)
    events = {
        event["request_id"]: event
        for event in (json.loads(record.message) for record in caplog.records if record.name == "uvicorn.error.gateway")
    }
    assert [events[request_id]["cache_status"] for request_id in ids] == [
        "miss", "exact_hit", "semantic_hit", "bypass", "not_checked"
    ]
    entry_id = events[ids[0]]["cache_entry_id"]
    assert entry_id and all(events[request_id]["cache_entry_id"] == entry_id for request_id in ids[:3])
    assert events[ids[2]]["similarity_score"] >= cache.threshold
    assert events[ids[1]]["stage_latency_ms"] == {}
    assert events[ids[3]]["fallback_attempted"] is True
    assert events[ids[3]]["selected_provider"] == "openrouter"
    assert events[ids[3]]["provider"] == "groq"
    assert events[ids[4]]["status"] == 422
    assert "private telemetry" not in caplog.text
    assert "person@example.com" not in caplog.text
    assert "Private completion text" not in caplog.text
    for key, count in {"total_requests": 5, "errors": 1, "cache_hits": 2, "cache_misses": 1, "fallback_attempts": 1}.items():
        assert after[key] - before[key] == count
    assert after["cache_hit_rate"] == after["cache_hits"] / (after["cache_hits"] + after["cache_misses"])
    for stage, count in {"upstream": 3, "embedding": 4, "qdrant": 4}.items():
        assert after["stage_latency"][stage]["count"] - before["stage_latency"][stage]["count"] == count
        assert after["stage_latency"][stage]["average_ms"] >= 0

    before_savings = before["cost_savings"]
    after_savings = after["cost_savings"]
    assert after_savings["llm_calls_avoided"] - before_savings["llm_calls_avoided"] == 2
    assert after_savings["cache_hits_with_token_usage"] - before_savings["cache_hits_with_token_usage"] == 2
    assert after_savings["priced_cache_hits"] - before_savings["priced_cache_hits"] == 2
    assert after_savings["estimated_tokens_avoided"] - (before_savings["estimated_tokens_avoided"] or 0) == 30
    assert after_savings["estimated_cost_avoided_usd"] - (before_savings["estimated_cost_avoided_usd"] or 0) == pytest.approx(0.00004)


@pytest.mark.asyncio
async def test_unexpected_error_keeps_request_id(monkeypatch):
    def fail():
        raise RuntimeError("internal error detail")

    monkeypatch.setitem(app.dependency_overrides, get_llm_provider, fail)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="http://test"
    ) as client:
        response = await client.post("/v1/chat/completions", json={})
    assert response.status_code == 500
    assert response.headers["X-Request-ID"]
    assert response.text == "Internal Server Error"
