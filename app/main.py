from fastapi import FastAPI, Request
from starlette.responses import PlainTextResponse

from app.api.routes import router as api_router
from app.core.config import settings
from app.core.observability import GatewayMetrics, ObservabilityMiddleware

app = FastAPI(title=settings.PROJECT_NAME)
metrics = GatewayMetrics(settings.MODEL_PRICING_USD)
app.add_middleware(ObservabilityMiddleware, metrics=metrics)

app.include_router(api_router)


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.get("/metrics")
async def gateway_metrics():
    return {
        **metrics.snapshot(),
        "similarity_threshold": settings.SIMILARITY_THRESHOLD,
        "embedding_model": settings.EMBEDDING_MODEL_NAME,
    }


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception):
    # Starlette handles unexpected errors outside the request middleware.
    request_id = getattr(request.state, "request_id", None)
    headers = {"X-Request-ID": request_id} if request_id else None
    return PlainTextResponse("Internal Server Error", status_code=500, headers=headers)
