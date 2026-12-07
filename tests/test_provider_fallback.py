from unittest.mock import AsyncMock

import httpx
import pytest

from app.cache.exact_cache import InMemoryExactCache
from app.cache.locking import InMemoryLockManager, get_lock_manager
from app.cache.semantic_cache import SemanticCache, get_semantic_cache
from app.core.config import settings
from app.db.qdrant import QdrantService
from app.embeddings.service import get_embedding_service
from app.main import app
from app.providers.groq import GroqProvider
from app.providers.openrouter import OpenRouterProvider


@pytest.fixture
def gateway(monkeypatch):
    monkeypatch.setattr(settings, "DEFAULT_PROVIDER", "openrouter")
    monkeypatch.setattr(settings, "FALLBACK_PROVIDER", "groq")
    monkeypatch.setattr(settings, "FALLBACK_MODEL_MAP", {"primary-model": "fallback-model"})
    monkeypatch.setattr(settings, "OPENROUTER_API_KEY", "test-primary-key")
    monkeypatch.setattr(settings, "GROQ_API_KEY", "test-fallback-key")
    exact = InMemoryExactCache()
    qdrant = QdrantService(location=":memory:")
    cache = SemanticCache(exact, get_embedding_service(), qdrant)
    lock_manager = InMemoryLockManager()
    monkeypatch.setitem(app.dependency_overrides, get_semantic_cache, lambda: cache)
    monkeypatch.setitem(app.dependency_overrides, get_lock_manager, lambda: lock_manager)
    return exact, qdrant


def upstream_success(model):
    return httpx.Response(200, json={
        "id": f"completion-{model}",
        "model": model,
        "choices": [{"message": {"content": "Example response"}}],
    })


async def request_completion(content="  Explain   MACHINE learning!! ", headers=None, **fields):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        return await client.request(
            "POST",
            "/v1/chat/completions",
            headers=headers,
            json={"model": "primary-model", "messages": [{"role": "user", "content": content}], **fields},
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [httpx.ReadTimeout("timed out"), 402, 429, 503])
async def test_fallback_uses_mapped_model_and_leaves_primary_cache_empty(gateway, monkeypatch, failure):
    failure = httpx.Response(failure, text="upstream details") if isinstance(failure, int) else failure
    post = AsyncMock(side_effect=[failure, upstream_success("fallback-model"), upstream_success("primary-model")])
    monkeypatch.setattr(httpx.AsyncClient, "post", post)

    response = await request_completion()
    assert response.status_code == 200
    assert response.headers["X-Provider"] == "groq"
    assert response.headers["X-Cache"] == "MISS"
    assert response.json()["model"] == "fallback-model"

    primary, fallback = post.call_args_list
    assert primary.args == (OpenRouterProvider.API_URL,)
    assert fallback.args == (GroqProvider.API_URL,)
    original_payload = primary.kwargs["json"]
    assert original_payload["model"] == "primary-model"
    assert original_payload["messages"][0]["content"] == "  Explain   MACHINE learning!! "
    assert fallback.kwargs["json"] == {**original_payload, "model": "fallback-model"}
    exact, qdrant = gateway
    assert len(exact) == qdrant.count() == 0

    recovered = await request_completion()
    cached = await request_completion()
    assert recovered.headers["X-Provider"] == "openrouter"
    assert recovered.headers["X-Cache"] == "MISS"
    assert cached.headers["X-Cache"] == "HIT-EXACT"
    assert cached.json()["model"] == "primary-model"
    assert post.await_count == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("upstream_status", "headers", "fields", "expected_status"),
    [
        (400, None, {}, 502),
        (401, None, {}, 401),
        (503, {"X-Provider": "openrouter"}, {}, 502),
        (503, None, {"model": "unmapped"}, 502),
        (503, None, {"model_version": "2026-01"}, 502),
    ],
)
async def test_single_provider_errors_do_not_trigger_fallback(
    gateway, monkeypatch, upstream_status, headers, fields, expected_status
):
    post = AsyncMock(return_value=httpx.Response(upstream_status, text="private upstream details"))
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    response = await request_completion(headers=headers, **fields)
    assert response.status_code == expected_status
    assert "private upstream details" not in response.json()["detail"]
    assert post.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("secondary_status", [200, 401])
async def test_fallback_respects_pii_bypass_and_handles_both_failures(gateway, monkeypatch, secondary_status):
    secondary = upstream_success("fallback-model") if secondary_status == 200 else httpx.Response(401)
    post = AsyncMock(side_effect=[httpx.Response(503), secondary])
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    response = await request_completion(content="Send an email to person@example.com")
    if secondary_status == 200:
        assert response.status_code == 200
        assert response.headers["X-Cache"] == "BYPASS-PII"
        assert response.headers["X-Provider"] == "groq"
    else:
        assert response.status_code == 502
        assert response.json()["detail"] == "Both LLM providers failed to complete the request."
    exact, qdrant = gateway
    assert len(exact) == qdrant.count() == 0
    assert post.await_count == 2


@pytest.mark.asyncio
async def test_groq_capacity_error_uses_openrouter_when_provider_order_is_reversed(gateway, monkeypatch):
    monkeypatch.setattr(settings, "DEFAULT_PROVIDER", "groq")
    monkeypatch.setattr(settings, "FALLBACK_PROVIDER", "openrouter")
    post = AsyncMock(side_effect=[httpx.Response(498), upstream_success("fallback-model")])
    monkeypatch.setattr(httpx.AsyncClient, "post", post)

    response = await request_completion()
    assert response.status_code == 200
    assert response.headers["X-Provider"] == "openrouter"
    assert [call.args[0] for call in post.call_args_list] == [GroqProvider.API_URL, OpenRouterProvider.API_URL]
