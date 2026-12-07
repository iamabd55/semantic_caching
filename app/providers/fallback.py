from app.api.schemas import ChatCompletionRequest, ChatCompletionResponse
from app.core.observability import current_trace
from app.providers.base import LLMProvider, ProviderException, ProviderUnavailableError


class FallbackProvider(LLMProvider):
    def __init__(
        self, primary: LLMProvider, secondary: LLMProvider, model_map: dict[str, str]
    ) -> None:
        self.primary = primary
        self.secondary = secondary
        self.model_map = model_map
        self.name = primary.name
        self.completion_timeout = primary.completion_timeout + secondary.completion_timeout

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        response, _ = await self.complete_with_provider(request)
        return response

    async def complete_with_provider(
        self, request: ChatCompletionRequest
    ) -> tuple[ChatCompletionResponse, str]:
        try:
            return await self.primary.complete_with_provider(request)
        except ProviderUnavailableError:
            model = self.model_map.get(request.model)
            if model is None or request.model_version:
                raise

        fallback_request = request.model_copy(update={"model": model})
        trace = current_trace.get()
        if trace is not None:
            trace.fallback_attempted = True
        try:
            return await self.secondary.complete_with_provider(fallback_request)
        except ProviderException as exc:
            raise ProviderUnavailableError("Both LLM providers failed to complete the request.") from exc
