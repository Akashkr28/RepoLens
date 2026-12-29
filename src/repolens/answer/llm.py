"""The interface to language models, and its Claude implementation. Tests use a fake."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import dataclass
from typing import Literal, Protocol, cast

import anthropic
from anthropic.types import MessageParam


class LLMError(RuntimeError):
    """A failed model call, with a message that is safe to show to users."""

    def __init__(self, message: str, maybe_billed: bool = False):
        super().__init__(message)
        # True if the provider may have started working before the call failed.
        self.maybe_billed = maybe_billed


@dataclass(frozen=True)
class LLMRequest:
    model: str
    system: str
    messages: list[dict[str, str]]
    max_tokens: int
    effort: Literal["low", "medium", "high"] = "low"


@dataclass(frozen=True)
class LLMEnd:
    """Sent once, after the last piece of text."""

    # "end_turn" for a finished answer, "refusal" if the model declined, else why it stopped.
    stop_reason: str | None
    input_tokens: int
    output_tokens: int


class LLM(Protocol):
    def stream(self, request: LLMRequest) -> AsyncGenerator[str | LLMEnd, None]: ...


class AnthropicLLM:
    def __init__(self, api_key: str | None, timeout_seconds: float = 60):
        # Without a key the SDK would use any other Anthropic credential it finds on the machine,
        # so a missing key has to be an error here.
        self._client = (
            anthropic.AsyncAnthropic(
                api_key=api_key,
                timeout=anthropic.Timeout(timeout_seconds, connect=5),
                # The SDK waits longer after each failure and respects the API's retry-after.
                max_retries=2,
            )
            if api_key
            else None
        )

    async def stream(self, request: LLMRequest) -> AsyncGenerator[str | LLMEnd, None]:
        if self._client is None:
            raise LLMError("ANTHROPIC_API_KEY is not set. Add it to .env and restart.")
        try:
            async with self._client.messages.stream(
                model=request.model,
                system=request.system,
                messages=cast(list[MessageParam], request.messages),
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
            raise LLMError("Could not reach the model API.", maybe_billed=True) from error
        except anthropic.AnthropicError as error:
            raise LLMError("The model call failed.") from error
        usage = message.usage
        yield LLMEnd(message.stop_reason, usage.input_tokens, usage.output_tokens)


class TimeLimitedLLM:
    """Gives up if the model is silent for too long, before or during its answer.

    The SDKs' own timeouts don't cover this: retries and keep-alive messages extend them.
    """

    def __init__(self, llm: LLM, seconds: float):
        self._llm = llm
        self._seconds = seconds

    async def stream(self, request: LLMRequest) -> AsyncGenerator[str | LLMEnd, None]:
        async with aclosing(self._llm.stream(request)) as stream:
            while True:
                try:
                    item = await asyncio.wait_for(anext(stream), self._seconds)
                except StopAsyncIteration:
                    return
                except TimeoutError as error:
                    message = "The model took too long to respond. Try again."
                    raise LLMError(message, maybe_billed=True) from error
                yield item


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
