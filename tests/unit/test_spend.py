import asyncio

import pytest

from repolens.answer.build import build_capped_llm
from repolens.answer.llm import LLMEnd, LLMError, LLMRequest, TimeLimitedLLM, complete
from repolens.answer.spend import CappedLLM, SpendLedger, highest_cost
from repolens.config import Price, Settings

PRICE = Price(input=10, output=100)
REQUEST = LLMRequest("m", "x" * 100, [{"role": "user", "content": "é" * 350}], max_tokens=1000)
# 100 + 700 bytes + 200 overhead = 1,000 input tokens at most.
HIGHEST = (1000 * 10 + 1000 * 100) / 1e6


class FakeLLM:
    def __init__(self, *items):
        self.items = items
        self.calls = 0

    async def stream(self, request):
        self.calls += 1
        for item in self.items:
            if isinstance(item, Exception):
                raise item
            yield item


@pytest.fixture
def day():
    return ["2026-01-01"]


@pytest.fixture
def ledger(day):
    return SpendLedger(":memory:", daily_cap_usd=0.25, day=lambda: day[0])


def ask(ledger, *items):
    return asyncio.run(complete(CappedLLM(FakeLLM(*items), ledger, {"m": PRICE}), REQUEST))


def test_highest_cost():
    assert highest_cost(REQUEST, PRICE) == pytest.approx(HIGHEST)


def test_real_cost_replaces_the_reservation(ledger):
    ask(ledger, "hi", LLMEnd("end_turn", 100, 10))
    assert ledger.spent() == pytest.approx((100 * 10 + 10 * 100) / 1e6)


def test_cap_stops_calls_and_resets_the_next_day(ledger, day):
    # Two replies without usage keep their full reservations: 0.22 of 0.25.
    for _ in range(2):
        ask(ledger, "hi")
    llm = FakeLLM("hi")
    capped = CappedLLM(llm, ledger, {"m": PRICE})
    with pytest.raises(LLMError, match="limit for today"):
        asyncio.run(complete(capped, REQUEST))
    assert llm.calls == 0
    day[0] = "2026-01-02"
    asyncio.run(complete(capped, REQUEST))
    assert llm.calls == 1


def test_simultaneous_requests_cannot_exceed_the_cap_together(ledger):
    class SlowLLM(FakeLLM):
        async def stream(self, request):
            self.calls += 1
            await asyncio.sleep(0.01)
            yield LLMEnd("end_turn", 1, 1)

    llm = SlowLLM()
    capped = CappedLLM(llm, ledger, {"m": PRICE})

    async def run():
        calls = (complete(capped, REQUEST) for _ in range(20))
        return await asyncio.gather(*calls, return_exceptions=True)

    failed = [r for r in asyncio.run(run()) if isinstance(r, LLMError)]
    assert llm.calls == 2 and len(failed) == 18


@pytest.mark.parametrize(
    ("items", "kept"),
    [
        ([LLMError("rate limited")], 0),
        ([LLMError("timed out", maybe_billed=True)], HIGHEST),
        (["half an answer", LLMError("cut off")], HIGHEST),
        ([RuntimeError("bug")], HIGHEST),
    ],
)
def test_failures_are_only_free_if_nothing_can_have_been_billed(ledger, items, kept):
    with pytest.raises((LLMError, RuntimeError)):
        ask(ledger, *items)
    assert ledger.spent() == pytest.approx(kept)


def test_leaving_early_keeps_the_reservation(ledger):
    capped = CappedLLM(FakeLLM("a", "b"), ledger, {"m": PRICE})

    async def leave():
        stream = capped.stream(REQUEST)
        await anext(stream)
        await stream.aclose()

    asyncio.run(leave())
    assert ledger.spent() == pytest.approx(HIGHEST)


def test_restart_does_not_reset_the_budget(tmp_path):
    path = tmp_path / "x" / "db"
    SpendLedger(path, 1.0).reserve(0.6)
    assert SpendLedger(path, 1.0).reserve(0.6) is None


def test_demo_mode_needs_known_prices(tmp_path):
    settings = Settings(_env_file=None, data_dir=tmp_path, answer_model="new", demo_mode=True)
    with pytest.raises(ValueError, match="price for new"):
        build_capped_llm(settings)


def test_silent_model_is_given_up(ledger):
    class SilentLLM(FakeLLM):
        closed = False

        async def stream(self, request):
            try:
                yield "first"
                await asyncio.sleep(10)
            finally:
                self.closed = True

    llm = SilentLLM()
    with pytest.raises(LLMError, match="too long") as caught:
        asyncio.run(complete(TimeLimitedLLM(llm, 0.02), REQUEST))
    assert caught.value.maybe_billed and llm.closed


def test_time_limit_is_per_piece_not_for_the_whole_answer():
    class SteadyLLM(FakeLLM):
        async def stream(self, request):
            for _ in range(5):
                await asyncio.sleep(0.02)
                yield "x"

    text, _ = asyncio.run(complete(TimeLimitedLLM(SteadyLLM(), 0.06), REQUEST))
    assert text == "xxxxx"
