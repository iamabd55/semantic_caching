from typing import Optional

from app.api.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    ChoiceMessage,
    Usage,
)
from app.core.config import settings
from app.providers.base import (
    LLMProvider,
    ProviderAuthenticationError,
    post_completion,
)


class GroqProvider(LLMProvider):
    """
    Groq Cloud API provider implementation.
    Uses Groq's high-speed LPU inference endpoint compatible with the OpenAI API format.
    """

    name: str = "groq"
    API_URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, api_key: Optional[str] = None, timeout: float = 60.0):
        self.api_key = api_key or settings.GROQ_API_KEY
        self.completion_timeout = timeout

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        if not self.api_key:
            raise ProviderAuthenticationError(
                "Groq API key is not configured. Please set GROQ_API_KEY in .env"
            )

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": request.model,
            "messages": [msg.model_dump() for msg in request.messages],
            "temperature": request.temperature,
        }
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens

        return await post_completion(
            "Groq", self.API_URL, headers, payload, self.completion_timeout, self._format_response,
            capacity_statuses=(498,),
        )

    def _format_response(self, data: dict) -> ChatCompletionResponse:
        choices = []
        for choice in data.get("choices", []):
            msg = choice.get("message", {})
            choices.append(
                Choice(
                    index=choice.get("index", 0),
                    message=ChoiceMessage(
                        role=msg.get("role", "assistant"),
                        content=msg.get("content", ""),
                    ),
                    finish_reason=choice.get("finish_reason", "stop"),
                )
            )

        usage_data = data.get("usage")
        usage = Usage.model_validate(usage_data) if usage_data else None

        return ChatCompletionResponse(
            id=data.get("id", ""),
            model=data.get("model", ""),
            choices=choices,
            usage=usage,
        )
