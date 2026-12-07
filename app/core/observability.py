import json
import logging
import re
from collections import defaultdict, deque
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Lock
from time import perf_counter
from uuid import uuid4

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.api.schemas import Usage
from app.core.pricing import CacheSavings, TokenPricing
from app.core.statistics import calculate_percentile

logger = logging.getLogger("uvicorn.error.gateway")
LATENCY_SAMPLE_LIMIT = 1024


@dataclass
class RequestTrace:
    request_id: str = field(default_factory=lambda: uuid4().hex)
    cache_status: str = "not_checked"
    tenant_id: str | None = None
    model: str | None = None
    selected_provider: str | None = None
    provider: str | None = None
    fallback_attempted: bool = False
    cache_entry_id: str | None = None
    cached_usage: Usage | None = None
    cache_source_provider: str | None = None
    similarity_score: float | None = None
    stage_times_ms: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))


current_trace: ContextVar[RequestTrace | None] = ContextVar("current_trace", default=None)


@contextmanager
def time_stage(stage: str) -> Iterator[None]:
    trace = current_trace.get()
    if trace is None:
        yield
        return
    started = perf_counter()
    try:
        yield
    finally:
        trace.stage_times_ms[stage].append((perf_counter() - started) * 1000)


@dataclass
class Latency:
    count: int = 0
    total_ms: float = 0.0
    recent_ms: deque[float] = field(default_factory=lambda: deque(maxlen=LATENCY_SAMPLE_LIMIT))

    def add(self, samples: list[float]) -> None:
        self.count += len(samples)
        self.total_ms += sum(samples)
        self.recent_ms.extend(samples)

    def snapshot(self) -> dict:
        recent = sorted(self.recent_ms)
        return {
            "count": self.count,
            "average_ms": round(self.total_ms / self.count, 3) if self.count else None,
            "recent_count": len(recent),
            "p50_ms": round(calculate_percentile(recent, 50), 3) if recent else None,
            "p95_ms": round(calculate_percentile(recent, 95), 3) if recent else None,
        }


class GatewayMetrics:
    def __init__(self, pricing: dict[str, dict[str, TokenPricing]]) -> None:
        self._lock = Lock()
        self._pricing = pricing
        self._savings = CacheSavings()
        self._errors = 0
        self._fallback_attempts = 0
        self._overall = Latency()
        self._hits = Latency()
        self._outcomes = {
            outcome: Latency() for outcome in ("exact_hit", "semantic_hit", "miss", "bypass", "not_checked")
        }
        self._stages = {stage: Latency() for stage in ("embedding", "qdrant", "upstream")}

    def record(self, trace: RequestTrace, status: int, latency_ms: float) -> None:
        with self._lock:
            self._errors += int(status >= 400)
            self._fallback_attempts += int(trace.fallback_attempted)
            self._overall.add([latency_ms])
            self._outcomes[trace.cache_status].add([latency_ms])
            if trace.cache_status in ("exact_hit", "semantic_hit"):
                self._hits.add([latency_ms])
            for stage, samples in trace.stage_times_ms.items():
                self._stages[stage].add(samples)
            if 200 <= status < 300 and trace.cache_status in ("exact_hit", "semantic_hit"):
                provider_rates = self._pricing.get(trace.cache_source_provider or "", {})
                rates = provider_rates.get(trace.model or "")
                self._savings.record_hit(trace.cached_usage, rates)

    def snapshot(self) -> dict:
        with self._lock:
            hits = self._outcomes["exact_hit"].count + self._outcomes["semantic_hit"].count
            misses = self._outcomes["miss"].count
            return {
                "total_requests": self._overall.count,
                "errors": self._errors,
                "fallback_attempts": self._fallback_attempts,
                "cache_hits": hits,
                "cache_misses": misses,
                "cache_hit_rate": hits / (hits + misses) if hits + misses else None,
                "latency_sample_limit": LATENCY_SAMPLE_LIMIT,
                "request_latency": {
                    "overall": self._overall.snapshot(),
                    "cache_hits": self._hits.snapshot(),
                    **{name: value.snapshot() for name, value in self._outcomes.items()},
                },
                "stage_latency": {name: value.snapshot() for name, value in self._stages.items()},
                "cost_savings": self._savings.snapshot(),
            }


class ObservabilityMiddleware:
    def __init__(self, app: ASGIApp, metrics: GatewayMetrics) -> None:
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        trace = RequestTrace()
        scope.setdefault("state", {})["request_id"] = trace.request_id
        token = current_trace.set(trace)
        started = perf_counter()
        status = 500

        async def send_with_request_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)["X-Request-ID"] = trace.request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            current_trace.reset(token)
            latency_ms = (perf_counter() - started) * 1000
            route = getattr(scope.get("route"), "path", None)
            if scope["method"] == "POST" and route == "/v1/chat/completions":
                self.metrics.record(trace, status, latency_ms)
            model = trace.model
            if model is not None and not re.fullmatch(r"[\w:./@+-]{1,128}", model, re.ASCII):
                model = None
            logger.info(json.dumps({
                "event": "http_request",
                "request_id": trace.request_id,
                "route": route,
                "status": status,
                "latency_ms": round(latency_ms, 3),
                "cache_status": trace.cache_status,
                "cache_entry_id": trace.cache_entry_id,
                "similarity_score": trace.similarity_score,
                "tenant_id": trace.tenant_id,
                "model": model,
                "selected_provider": trace.selected_provider,
                "provider": trace.provider,
                "fallback_attempted": trace.fallback_attempted,
                "stage_latency_ms": {stage: round(sum(times), 3) for stage, times in trace.stage_times_ms.items()},
            }))
