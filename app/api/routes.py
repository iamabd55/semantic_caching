from typing import Optional
from fastapi import APIRouter, Depends, Header, HTTPException, Response, status

from app.api.schemas import ChatCompletionRequest, ChatCompletionResponse
from app.cache.exact_cache import get_exact_cache
from app.cache.hashing import compute_request_hash
from app.cache.locking import LockManager, get_lock_manager
from app.cache.pii import check_request_pii
from app.cache.semantic_cache import CacheResult, SemanticCache, exact_cache_key, get_semantic_cache
from app.core.observability import current_trace
from app.core.security import get_cache_ttl, get_tenant_id
from app.providers.base import (
    LLMProvider,
    ProviderAuthenticationError,
    ProviderException,
)
from app.providers.factory import get_provider_route

router = APIRouter(prefix="/v1", tags=["Chat Completions"])


def get_llm_provider(
    x_provider: Optional[str] = Header(default=None, alias="X-Provider"),
) -> LLMProvider:
    """Dependency provider returning the requested or default configured LLM provider."""
    try:
        return get_provider_route(x_provider)
    except ProviderException as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )


async def _complete_request(
    provider: LLMProvider, request: ChatCompletionRequest, response: Response
) -> tuple[ChatCompletionResponse, str]:
    try:
        completion, provider_name = await provider.complete_with_provider(request)
    except ProviderAuthenticationError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc
    except ProviderException as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    response.headers["X-Provider"] = provider_name
    trace = current_trace.get()
    if trace is not None:
        trace.provider = provider_name
    return completion, provider_name


def _record_cache_lookup(response: Response, result: CacheResult) -> None:
    hit = result.hit and result.response is not None
    trace = current_trace.get()
    if trace is not None:
        trace.similarity_score = result.similarity_score
        trace.cache_entry_id = result.cache_entry_id
        trace.cache_status = f"{result.hit_type.lower()}_hit" if hit and result.hit_type else "miss"

    if result.hit and result.response is not None:
        if trace is not None:
            trace.cached_usage = result.response.usage
            if isinstance(result.source_provider, str):
                trace.cache_source_provider = result.source_provider
        response.headers["X-Cache"] = f"HIT-{result.hit_type}"
        if result.similarity_score is not None:
            response.headers["X-Cache-Score"] = f"{result.similarity_score:.4f}"


@router.post(
    "/chat/completions",
    response_model=ChatCompletionResponse,
    status_code=status.HTTP_200_OK,
)
async def create_chat_completion(
    request: ChatCompletionRequest,
    response: Response,
    provider: LLMProvider = Depends(get_llm_provider),
    cache: SemanticCache = Depends(get_semantic_cache),
    lock_manager: LockManager = Depends(get_lock_manager),
    tenant_id: str = Depends(get_tenant_id),
    ttl_seconds: int = Depends(get_cache_ttl),
) -> ChatCompletionResponse:
    """
    Forward chat completion request to semantic cache or upstream LLM provider.
    0. PII Policy: If sensitive PII is detected, bypass caching completely (do not read/write cache).
    1. Tier 1 & 2: Check ExactCache and Qdrant via SemanticCache within tenant partition.
    2. On HIT: return cached response with X-Cache: HIT-EXACT or HIT-SEMANTIC.
    3. On MISS: Acquire single-flight lock, re-check cache (double-checked locking),
       query upstream provider, store in cache with tenant_id and TTL, and return response with X-Cache: MISS.
    """
    response.headers["X-Tenant-ID"] = tenant_id
    response.headers["X-Cache-TTL"] = str(ttl_seconds)
    response.headers["X-Provider"] = provider.name
    trace = current_trace.get()
    if trace is not None:
        trace.tenant_id = tenant_id
        trace.model = request.model
        trace.selected_provider = provider.name

    # 0. PII Guard: Bypass cache completely to avoid persisting or cross-contaminating sensitive data
    has_pii, pii_type = check_request_pii(request)
    if has_pii:
        if trace is not None:
            trace.cache_status = "bypass"
        response.headers["X-Cache"] = "BYPASS-PII"
        response.headers["X-Cache-Bypass-Reason"] = f"PII_DETECTED:{pii_type}"
        llm_response, _ = await _complete_request(provider, request, response)
        return llm_response

    # 1. Initial Cache Lookup within tenant boundary
    cache_result = await cache.lookup(request, tenant_id=tenant_id, provider=provider.name)
    _record_cache_lookup(response, cache_result)
    if cache_result.hit and cache_result.response is not None:
        return cache_result.response

    # 2. Cache Miss: Acquire single-flight lock namespaced by tenant and model
    lock_key = exact_cache_key(compute_request_hash(request), tenant_id, provider.name)
    # Keep the lease for both provider attempts plus the existing cache-work allowance.
    async with lock_manager.lock(lock_key, lease_time=provider.completion_timeout + 30):
        # 3. Double-Checked Locking: Check if earlier lock holder populated the cache
        recheck_result = await cache.lookup(request, tenant_id=tenant_id, provider=provider.name)
        _record_cache_lookup(response, recheck_result)
        if recheck_result.hit and recheck_result.response is not None:
            return recheck_result.response

        # 4. Query upstream provider with ORIGINAL request untouched
        response.headers["X-Cache"] = "MISS"
        llm_response, provider_name = await _complete_request(provider, request, response)

        # A fallback may use a different model and must not populate the primary cache.
        if provider_name == provider.name:
            entry_id = await cache.store(
                request, llm_response, tenant_id=tenant_id, ttl_seconds=ttl_seconds, provider=provider_name
            )
            if trace is not None:
                trace.cache_entry_id = entry_id

        return llm_response



