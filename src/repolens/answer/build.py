"""Create the LLM client chosen in the settings."""

from repolens.answer.gemini import GeminiLLM
from repolens.answer.llm import LLM, AnthropicLLM, TimeLimitedLLM
from repolens.answer.spend import CappedLLM, SpendLedger
from repolens.config import Settings


def build_llm(settings: Settings) -> LLM:
    key = settings.active_api_key
    seconds = settings.llm_timeout_seconds
    client: LLM
    if settings.llm_provider == "gemini":
        client = GeminiLLM(key, seconds)
    else:
        client = AnthropicLLM(key, seconds)
    return TimeLimitedLLM(client, seconds)


def build_capped_llm(settings: Settings) -> LLM:
    """For a public demo. Refuses to start if a cost can't be calculated."""
    for model in (settings.active_answer_model, settings.active_rewrite_model):
        if model not in settings.model_prices:
            raise ValueError(f"Demo mode needs a price for {model} in REPOLENS_MODEL_PRICES")
    ledger = SpendLedger(settings.data_dir / "repolens.db", settings.daily_spend_cap_usd)
    return CappedLLM(build_llm(settings), ledger, settings.model_prices)
