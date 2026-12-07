from typing import Optional

from app.core.config import settings
from app.providers.base import LLMProvider, ProviderException
from app.providers.fallback import FallbackProvider
from app.providers.groq import GroqProvider
from app.providers.openrouter import OpenRouterProvider


def get_provider(provider_name: Optional[str] = None) -> LLMProvider:
    """
    Factory function to instantiate an LLMProvider based on provider name.
    Falls back to settings.DEFAULT_PROVIDER ('openrouter') if not specified.
    """
    name = (provider_name or settings.DEFAULT_PROVIDER).strip().lower()
    if name == "openrouter":
        return OpenRouterProvider()
    elif name == "groq":
        return GroqProvider()
    else:
        raise ProviderException(
            f"Unsupported LLM provider '{name}'. Supported providers are: 'openrouter', 'groq'."
        )


def get_provider_route(provider_name: Optional[str] = None) -> LLMProvider:
    primary = get_provider(provider_name)
    if provider_name is not None or not settings.FALLBACK_PROVIDER:
        return primary
    secondary = get_provider(settings.FALLBACK_PROVIDER)
    return FallbackProvider(primary, secondary, settings.FALLBACK_MODEL_MAP)
