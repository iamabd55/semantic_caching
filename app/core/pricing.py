from dataclasses import dataclass

from pydantic import BaseModel, Field

from app.api.schemas import Usage


class TokenPricing(BaseModel):
    """USD per million input and output tokens for a provider model."""

    prompt_price_per_m: float = Field(ge=0, allow_inf_nan=False)
    completion_price_per_m: float = Field(ge=0, allow_inf_nan=False)


def calculate_token_cost(
    prompt_tokens: int, completion_tokens: int, prompt_price_per_m: float, completion_price_per_m: float
) -> float:
    return (prompt_tokens / 1_000_000) * prompt_price_per_m + (completion_tokens / 1_000_000) * completion_price_per_m


@dataclass
class CacheSavings:
    calls_avoided: int = 0
    hits_with_usage: int = 0
    priced_hits: int = 0
    prompt_tokens_avoided: int = 0
    completion_tokens_avoided: int = 0
    estimated_usd: float = 0.0

    def record_hit(self, usage: Usage | None, rates: TokenPricing | None) -> None:
        self.calls_avoided += 1
        if usage is None or not {"prompt_tokens", "completion_tokens"} <= usage.model_fields_set:
            return
        if usage.prompt_tokens < 0 or usage.completion_tokens < 0:
            return

        self.hits_with_usage += 1
        self.prompt_tokens_avoided += usage.prompt_tokens
        self.completion_tokens_avoided += usage.completion_tokens
        if rates is not None:
            self.priced_hits += 1
            self.estimated_usd += calculate_token_cost(
                usage.prompt_tokens, usage.completion_tokens, rates.prompt_price_per_m, rates.completion_price_per_m
            )

    def snapshot(self) -> dict:
        return {
            "llm_calls_avoided": self.calls_avoided,
            "cache_hits_with_token_usage": self.hits_with_usage,
            "priced_cache_hits": self.priced_hits,
            "estimated_prompt_tokens_avoided": self.prompt_tokens_avoided if self.hits_with_usage else None,
            "estimated_completion_tokens_avoided": self.completion_tokens_avoided if self.hits_with_usage else None,
            "estimated_tokens_avoided": (
                self.prompt_tokens_avoided + self.completion_tokens_avoided if self.hits_with_usage else None
            ),
            "estimated_cost_avoided_usd": round(self.estimated_usd, 12) if self.priced_hits else None,
        }
