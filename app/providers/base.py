from abc import ABC, abstractmethod
from asyncio import timeout
from collections.abc import Callable

import httpx

from app.api.schemas import ChatCompletionRequest, ChatCompletionResponse
from app.core.observability import time_stage


class ProviderException(Exception):
    """Base exception for provider errors."""
    pass


class ProviderAuthenticationError(ProviderException):
    """Raised when provider authentication fails (e.g. missing or invalid API key)."""
    pass


class ProviderUnavailableError(ProviderException):
    """An upstream failure that permits trying another provider."""


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""
    name: str = "custom"
    completion_timeout: float = 0

    @abstractmethod
    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """Send chat completion request to the LLM provider and return response."""
        pass

    async def complete_with_provider(
        self, request: ChatCompletionRequest
    ) -> tuple[ChatCompletionResponse, str]:
        with time_stage("upstream"):
            return await self.complete(request), self.name


async def post_completion(
    provider: str,
    url: str,
    headers: dict[str, str],
    payload: dict,
    request_timeout: float,
    format_response: Callable[[dict], ChatCompletionResponse],
    capacity_statuses: tuple[int, ...] = (),
) -> ChatCompletionResponse:
    try:
        async with timeout(request_timeout), httpx.AsyncClient(timeout=request_timeout) as client:
            response = await client.post(url, json=payload, headers=headers)
    except (TimeoutError, httpx.TimeoutException) as exc:
        raise ProviderUnavailableError(f"{provider} request timed out.") from exc
    except httpx.RequestError as exc:
        raise ProviderUnavailableError(f"{provider} network error.") from exc

    status = response.status_code
    if status in (401, 403):
        raise ProviderAuthenticationError(f"{provider} authentication failed.")
    if response.is_server_error or status in (402, 408, 429, *capacity_statuses):
        raise ProviderUnavailableError(f"{provider} request failed with status {status}.")
    if not response.is_success:
        raise ProviderException(f"{provider} request failed with status {status}.")

    try:
        data = response.json()
    except ValueError as exc:
        raise ProviderUnavailableError(f"{provider} returned invalid JSON.") from exc
    if not isinstance(data, dict) or data.get("error") or not data.get("choices"):
        raise ProviderUnavailableError(f"{provider} returned no completion.")
    try:
        return format_response(data)
    except (ValueError, TypeError, AttributeError) as exc:
        raise ProviderUnavailableError(f"{provider} returned an invalid completion.") from exc
