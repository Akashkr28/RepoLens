import asyncio
from types import SimpleNamespace as Obj

import httpx
import pytest
from google.genai._interactions import APIConnectionError, APIStatusError

from repolens.answer.build import build_llm
from repolens.answer.gemini import GeminiLLM
from repolens.answer.llm import AnthropicLLM, LLMEnd, LLMError, LLMRequest, complete
from repolens.config import Settings

REQUEST = LLMRequest(
    model="gemini-x",
    system="rules",
    messages=[
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "two"},
        {"role": "user", "content": "three"},
    ],
    max_tokens=500,
)


def text(value):
    return Obj(event_type="step.delta", delta=Obj(type="text", text=value))


def completed(status="completed"):
    usage = Obj(total_input_tokens=50, total_output_tokens=7, total_thought_tokens=20)
    return Obj(event_type="interaction.completed", interaction=Obj(status=status, usage=usage))


THOUGHT = Obj(event_type="step.delta", delta=Obj(type="thought_signature", signature="x"))


class FakeInteractions:
    def __init__(self, outcome):
        self.outcome = outcome

    async def create(self, **arguments):
        self.arguments = arguments
        if isinstance(self.outcome, Exception):
            raise self.outcome

        async def events():
            for event in self.outcome:
                yield event

        return events()


def run(outcome):
    llm = GeminiLLM("test-key")
    interactions = FakeInteractions(outcome)
    llm._client = Obj(aio=Obj(interactions=interactions))
    return asyncio.run(complete(llm, REQUEST)), interactions


def status_error(code, message="bad"):
    response = httpx.Response(code, request=httpx.Request("POST", "http://test"))
    return APIStatusError(message, response=response, body=None)


def test_streams_text_and_counts_thinking_as_output():
    result, _ = run([Obj(event_type="step.start"), THOUGHT, text("Hel"), text("lo"), completed()])
    assert result == ("Hello", LLMEnd("end_turn", input_tokens=50, output_tokens=27))


def test_request_is_stateless_and_keeps_roles():
    _, interactions = run([text("x"), completed()])
    sent = interactions.arguments
    assert sent["store"] is False
    assert sent["system_instruction"] == "rules"
    assert [step["type"] for step in sent["input"]] == ["user_input", "model_output", "user_input"]
    assert sent["generation_config"] == {"max_output_tokens": 500, "thinking_level": "low"}


def test_output_limit_is_not_a_finished_answer():
    (_, end), _ = run([text("x"), completed("incomplete")])
    assert end.stop_reason == "incomplete"


@pytest.mark.parametrize(
    ("outcome", "message"),
    [
        ([text("half")], "cut off"),
        ([completed("failed")], "failed"),
        ([text("half"), Obj(event_type="error", error="why")], "error"),
        (status_error(401), "key was rejected"),
        (status_error(400, "API key not valid"), "key was rejected"),
        (status_error(429), "quota"),
        (status_error(503), "503"),
        (APIConnectionError(request=httpx.Request("POST", "http://test")), "reach"),
    ],
)
def test_failures_become_llm_errors(outcome, message):
    with pytest.raises(LLMError, match=message):
        run(outcome)


def test_missing_key_never_falls_back_to_the_environment(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "someone-elses")
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        asyncio.run(complete(GeminiLLM(None), REQUEST))


def test_provider_setting_selects_client_and_models():
    claude = Settings(_env_file=None)
    gemini = Settings(_env_file=None, llm_provider="gemini")
    assert isinstance(build_llm(claude)._llm, AnthropicLLM)
    assert isinstance(build_llm(gemini)._llm, GeminiLLM)
    assert claude.active_answer_model == "claude-sonnet-5-6"
    assert claude.active_rewrite_model == "claude-haiku-5-5"
    assert gemini.active_answer_model == gemini.active_rewrite_model == "gemini-3.5-flash-lite"
