"""The interface to language models, and its Claude implementation. Tests use a fake."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

import anthropic


class LLMError(RuntimeError):
    """A failed model call, with a message that is safe to show to users."""


@dataclass(frozen=True)
class LLMRequest:
    model: str
    system: str
    messages: list[dict[str, str]]
    max_tokens: int
    effort: str = "low"


@dataclass(frozen=True)
class LLMEnd:
    """Sent once, after the last piece of text."""

    # "end_turn" for a finished answer, "refusal" if the model declined, else why it stopped.
    stop_reason: str | None
    input_tokens: int
    output_tokens: int


class LLM(Protocol):
    def stream(self, request: LLMRequest) -> AsyncIterator[str | LLMEnd]: ...


class AnthropicLLM:
    def __init__(self, api_key: str | None):
        # Without a key the SDK would use any other Anthropic credential it finds on the machine,
        # so a missing key has to be an error here.
        self._client = anthropic.AsyncAnthropic(api_key=api_key) if api_key else None

    async def stream(self, request: LLMRequest) -> AsyncIterator[str | LLMEnd]:
        if self._client is None:
            raise LLMError("ANTHROPIC_API_KEY is not set. Add it to .env and restart.")
        try:
            async with self._client.messages.stream(
                model=request.model,
                system=request.system,
                messages=request.messages,
                max_tokens=request.max_tokens,
                output_config={"effort": request.effort},
            ) as stream:
                async for text in stream.text_stream:
                    yield text
                message = await stream.get_final_message()
        except anthropic.AuthenticationError as error:
            raise LLMError("The Anthropic API key was rejected.") from error
        except anthropic.RateLimitError as error:
            raise LLMError("The model is rate limited. Try again shortly.") from error
        except anthropic.APIStatusError as error:
            raise LLMError(f"The model API returned an error ({error.status_code}).") from error
        except anthropic.APIConnectionError as error:
            raise LLMError("Could not reach the model API.") from error
        except anthropic.AnthropicError as error:
            raise LLMError("The model call failed.") from error
        usage = message.usage
        yield LLMEnd(message.stop_reason, usage.input_tokens, usage.output_tokens)


async def complete(llm: LLM, request: LLMRequest) -> tuple[str, LLMEnd]:
    """Collect a whole reply, for calls whose text isn't shown as it arrives."""
    parts: list[str] = []
    end = LLMEnd(None, 0, 0)
    async for item in llm.stream(request):
        if isinstance(item, LLMEnd):
            end = item
        else:
            parts.append(item)
    return "".join(parts), end
