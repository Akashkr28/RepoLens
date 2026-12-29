"""Google Gemini behind the same interface as Claude, for development on its free tier."""

import logging
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any, cast

from google import genai
from google.genai import types

# Interactions API errors don't inherit from the public google.genai.errors.APIError, and this is
# the only place that exports them. uv.lock pins the version.
from google.genai._interactions import APIConnectionError, APIError, APIStatusError

from repolens.answer.llm import LLMEnd, LLMError, LLMRequest

logger = logging.getLogger(__name__)


class GeminiLLM:
    def __init__(self, api_key: str | None, timeout_seconds: float = 60):
        # As for Claude: never fall back to another key found on the machine.
        options = types.HttpOptions(
            timeout=int(timeout_seconds * 1000),
            # The first attempt plus two retries, with growing waits between them.
            retry_options=types.HttpRetryOptions(attempts=3),
        )
        self._client = genai.Client(api_key=api_key, http_options=options) if api_key else None

    async def stream(self, request: LLMRequest) -> AsyncGenerator[str | LLMEnd, None]:
        if self._client is None:
            raise LLMError("GEMINI_API_KEY is not set. Add it to .env and restart.")
        end = None
        try:
            events = await self._client.aio.interactions.create(
                model=request.model,
                system_instruction=request.system,
                input=[_to_step(message) for message in request.messages],
                generation_config={
                    "max_output_tokens": request.max_tokens,
                    "thinking_level": request.effort,
                },
                store=False,
                stream=True,
            )
            # The declared type also covers calls without stream=True.
            async for event in cast(AsyncIterator[Any], events):
                if event.event_type == "step.delta" and event.delta.type == "text":
                    yield event.delta.text
                elif event.event_type == "interaction.completed":
                    end = _to_end(event.interaction)
                elif event.event_type == "error":
                    # Logged, not shown: provider messages can hold account details.
                    logger.warning("Gemini stream error: %s", event.error)
                    raise LLMError("The model API returned an error while answering.")
        except APIStatusError as error:
            raise LLMError(_describe(error)) from error
        except APIConnectionError as error:
            raise LLMError("Could not reach the model API.", maybe_billed=True) from error
        except APIError as error:
            raise LLMError("The model call failed.") from error
        if end is None:
            # The SDK doesn't report a connection that drops partway through an answer.
            raise LLMError("The answer was cut off before it finished.", maybe_billed=True)
        yield end


def _to_step(message: dict[str, str]) -> dict[str, Any]:
    kind = "user_input" if message["role"] == "user" else "model_output"
    return {"type": kind, "content": [{"type": "text", "text": message["content"]}]}


def _to_end(interaction: Any) -> LLMEnd:
    if interaction.status not in ("completed", "incomplete"):
        raise LLMError(f"The model stopped without an answer ({interaction.status}).")
    usage = interaction.usage
    # Google counts thinking separately but bills it as output, as Claude's figure already does.
    return LLMEnd(
        stop_reason="end_turn" if interaction.status == "completed" else "incomplete",
        input_tokens=(usage.total_input_tokens or 0) if usage else 0,
        output_tokens=(usage.total_output_tokens or 0) + (usage.total_thought_tokens or 0)
        if usage
        else 0,
    )


def _describe(error: APIStatusError) -> str:
    # Google answers an invalid key with a plain 400, so the text has to be checked too.
    if error.status_code in (401, 403) or "api key" in str(error).lower():
        return "The Gemini API key was rejected."
    if error.status_code == 429:
        return "The Gemini rate limit or daily free quota is used up. Try again later."
    return f"The model API returned an error ({error.status_code})."
