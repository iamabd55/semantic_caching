import pytest
from pydantic import ValidationError

from app.api.schemas import Usage
from app.core.pricing import CacheSavings, TokenPricing


def test_missing_usage_and_missing_pricing_are_counted_without_filling_in_estimates():
    savings = CacheSavings()
    rates = TokenPricing(prompt_price_per_m=1, completion_price_per_m=2)

    savings.record_hit(None, rates)
    savings.record_hit(Usage(prompt_tokens=10), rates)
    savings.record_hit(Usage(prompt_tokens=-1, completion_tokens=20), rates)
    assert savings.snapshot()["estimated_tokens_avoided"] is None
    assert savings.snapshot()["estimated_cost_avoided_usd"] is None

    savings.record_hit(Usage(prompt_tokens=10, completion_tokens=20), None)
    assert savings.snapshot() == {
        "llm_calls_avoided": 4,
        "cache_hits_with_token_usage": 1,
        "priced_cache_hits": 0,
        "estimated_prompt_tokens_avoided": 10,
        "estimated_completion_tokens_avoided": 20,
        "estimated_tokens_avoided": 30,
        "estimated_cost_avoided_usd": None,
    }


def test_known_free_pricing_has_zero_estimated_cost():
    savings = CacheSavings()
    rates = TokenPricing(prompt_price_per_m=0, completion_price_per_m=0)
    savings.record_hit(Usage(prompt_tokens=10, completion_tokens=0), rates)
    assert savings.snapshot()["priced_cache_hits"] == 1
    assert savings.snapshot()["estimated_cost_avoided_usd"] == 0


@pytest.mark.parametrize("invalid_rate", [-1, float("inf"), float("nan")])
def test_invalid_model_rates_are_rejected(invalid_rate):
    with pytest.raises(ValidationError):
        TokenPricing(prompt_price_per_m=invalid_rate, completion_price_per_m=0)
