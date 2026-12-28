"""Create the LLM client chosen in the settings."""

from repolens.answer.gemini import GeminiLLM
from repolens.answer.llm import LLM, AnthropicLLM
from repolens.config import Settings


def build_llm(settings: Settings) -> LLM:
    if settings.llm_provider == "gemini":
        key, client = settings.gemini_api_key, GeminiLLM
    else:
        key, client = settings.anthropic_api_key, AnthropicLLM
    return client(key.get_secret_value() if key else None)
