"""
Unit tests for graph/llm_router.py — the free-tier fallback chain.

Inner models are LangChain fakes; the failures look like SDK errors (429 with
"try again in Xs", 401, 500). A fake clock makes cooldowns deterministic.
"""

import asyncio

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

from graph import nodes
from graph.llm_router import (
    AUTH_COOLDOWN_S,
    DEFAULT_RATE_LIMIT_COOLDOWN_S,
    AllProvidersFailed,
    FallbackChatModel,
    retry_after_seconds,
)
from graph.nodes import _classify_llm_error, llm_response_node
from tests.fakes import FakeAPIError, failing, rate_limited

PROMPT = [HumanMessage(content="hi")]


def ok(text: str = "Hello there friend.") -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=iter([AIMessage(content=text)]))


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


def chain(clock, *candidates, cooldowns=None) -> FallbackChatModel:
    return FallbackChatModel(candidates=list(candidates), cooldowns={} if cooldowns is None else cooldowns, clock=clock)


async def stream_text(model) -> tuple[str, dict]:
    text, meta = "", {}
    async for chunk in model.astream(PROMPT):
        text += chunk.content
        meta = {**chunk.response_metadata, **meta}
    return text, meta


class TestRetryAfter:
    @pytest.mark.parametrize(
        "message, seconds",
        [
            ("Please try again in 2s.", 2),
            ("Please try again in 1m30.5s.", 90.5),
            ("Please try again in 450ms.", 0.45),
            ("Please try again in 1h2m.", 3720),
            ('{"@type": "RetryInfo", "retryDelay": "37s"}', 37),
            ("Internal server error", None),
        ],
    )
    def test_parses_provider_messages(self, message, seconds):
        got = retry_after_seconds(Exception(message))

        assert got is None if seconds is None else got == pytest.approx(seconds)

    def test_retry_after_header_wins(self):
        # Real SDK errors (groq/openai) carry the HTTP response with headers.
        class Response:
            status_code = 429
            headers = {"retry-after": "7"}

        exc = Exception("Rate limit reached. Please try again in 2s.")
        exc.response = Response()

        assert retry_after_seconds(exc) == 7.0

    def test_unparseable_header_falls_back_to_message(self):
        class Response:
            headers = {"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}

        exc = Exception("Please try again in 3s.")
        exc.response = Response()

        assert retry_after_seconds(exc) == 3.0


class TestFallback:
    async def test_first_healthy_candidate_answers(self, clock):
        text, meta = await stream_text(chain(clock, ("a", ok("From A.")), ("b", ok("From B."))))

        assert text == "From A."
        assert meta["llm_candidate"] == "a"

    async def test_rate_limited_candidate_is_skipped_and_cooled_down(self, clock):
        model = chain(clock, ("a", failing(rate_limited("2s"))), ("b", ok("From B.")))

        text, meta = await stream_text(model)

        assert text == "From B."
        assert meta["llm_candidate"] == "b"
        assert model.cooldowns["a"] == pytest.approx(clock.now + 2)

    async def test_rate_limit_without_hint_uses_default_cooldown(self, clock):
        model = chain(clock, ("a", failing(FakeAPIError(429))), ("b", ok()))
        await stream_text(model)

        assert model.cooldowns["a"] == pytest.approx(clock.now + DEFAULT_RATE_LIMIT_COOLDOWN_S)

    @pytest.mark.parametrize("status", [401, 402, 403, 404])  # bad key, no plan, forbidden, model retired
    async def test_permanent_errors_get_a_long_cooldown(self, clock, status):
        model = chain(clock, ("a", failing(FakeAPIError(status))), ("b", ok()))
        await stream_text(model)

        assert model.cooldowns["a"] == pytest.approx(clock.now + AUTH_COOLDOWN_S)

    async def test_server_error_moves_on_without_cooldown(self, clock):
        model = chain(clock, ("a", failing(FakeAPIError(500))), ("b", ok("From B.")))
        text, _ = await stream_text(model)

        assert text == "From B."
        assert "a" not in model.cooldowns

    async def test_cooling_candidate_is_not_called(self, clock):
        a = failing(rate_limited())
        model = chain(clock, ("a", a), ("b", ok("From B.")), cooldowns={"a": clock.now + 10})

        text, _ = await stream_text(model)

        assert text == "From B."
        assert a.calls == 0

    async def test_candidate_is_used_again_after_cooldown_expires(self, clock):
        model = chain(clock, ("a", ok("From A.")), ("b", ok("From B.")), cooldowns={"a": clock.now + 10})
        clock.now += 11

        text, _ = await stream_text(model)

        assert text == "From A."

    async def test_when_all_are_cooling_the_soonest_is_tried_first(self, clock):
        model = chain(
            clock, ("a", ok("From A.")), ("b", ok("From B.")), cooldowns={"a": clock.now + 50, "b": clock.now + 5}
        )

        text, _ = await stream_text(model)

        assert text == "From B."
        assert "b" not in model.cooldowns  # success clears it

    async def test_all_failing_raises_and_is_classified_as_rate_limit(self, clock):
        model = chain(clock, ("a", failing(rate_limited())), ("b", failing(rate_limited())))

        with pytest.raises(AllProvidersFailed) as info:
            await stream_text(model)

        assert [name for name, _ in info.value.errors] == ["a", "b"]
        assert _classify_llm_error(info.value) == "rate_limit"

    async def test_mid_stream_failure_is_raised_not_switched(self, clock):
        # Text already reached the user; switching provider would splice two replies.
        b = ok("From B.")
        model = chain(clock, ("a", failing(FakeAPIError(500), after_tokens=2)), ("b", b))

        with pytest.raises(FakeAPIError):
            await stream_text(model)

    async def test_cancellation_is_not_swallowed(self, clock):
        model = chain(clock, ("a", failing(asyncio.CancelledError())), ("b", ok()))

        with pytest.raises(asyncio.CancelledError):
            await stream_text(model)

    async def test_ainvoke_falls_back_too(self, clock):
        model = chain(clock, ("a", failing(rate_limited())), ("b", ok("From B.")))

        msg = await model.ainvoke(PROMPT)

        assert msg.content == "From B."
        assert msg.response_metadata["llm_candidate"] == "b"


class TestFreeChainConfig:
    def test_one_candidate_per_key_and_missing_providers_skipped(self, monkeypatch):
        monkeypatch.setattr(nodes.settings, "llm_free_chain", "groq,cerebras,gemini")
        monkeypatch.setattr(nodes.settings, "groq_api_key", "k1, k2")
        monkeypatch.setattr(nodes.settings, "cerebras_api_key", "")
        monkeypatch.setattr(nodes.settings, "gemini_api_key", "g1")

        names = [n for n, _ in nodes.free_chain_candidates(temperature=0.7, num_predict=None, streaming=True)]

        assert names == [
            f"groq:{nodes.settings.groq_model}#1",
            f"groq:{nodes.settings.groq_model}#2",
            f"gemini:{nodes.settings.gemini_model}",
        ]

    def test_provider_model_entries_add_a_candidate_per_model(self, monkeypatch):
        monkeypatch.setattr(nodes.settings, "llm_free_chain", "groq,groq:openai/gpt-oss-120b")
        monkeypatch.setattr(nodes.settings, "groq_api_key", "k1")

        models = dict(nodes.free_chain_candidates(temperature=0.7, num_predict=None, streaming=True))

        assert list(models) == [f"groq:{nodes.settings.groq_model}", "groq:openai/gpt-oss-120b"]
        assert models["groq:openai/gpt-oss-120b"].model_name == "openai/gpt-oss-120b"

    def test_an_explicit_chain_replaces_the_default(self, monkeypatch):
        # The trace-review judge uses its own chain (settings.judge_chain).
        monkeypatch.setattr(nodes.settings, "groq_api_key", "k1")
        monkeypatch.setattr(nodes.settings, "gemini_api_key", "g1")

        names = [
            n
            for n, _ in nodes.free_chain_candidates(
                temperature=0, num_predict=None, streaming=False, chain="groq:openai/gpt-oss-120b,gemini"
            )
        ]

        assert names == ["groq:openai/gpt-oss-120b", f"gemini:{nodes.settings.gemini_model}"]

    def test_openai_compatible_providers_use_their_base_url(self, monkeypatch):
        monkeypatch.setattr(nodes.settings, "llm_free_chain", "cerebras,gemini")
        monkeypatch.setattr(nodes.settings, "cerebras_api_key", "c1")
        monkeypatch.setattr(nodes.settings, "gemini_api_key", "g1")

        models = dict(nodes.free_chain_candidates(temperature=0.7, num_predict=None, streaming=True))
        urls = [str(m.openai_api_base) for m in models.values()]

        assert urls == [nodes.OPENAI_COMPATIBLE_BASE_URLS["cerebras"], nodes.OPENAI_COMPATIBLE_BASE_URLS["gemini"]]

    def test_free_without_any_key_fails_clearly(self, monkeypatch):
        for p in ("groq", "cerebras", "gemini"):
            monkeypatch.setattr(nodes.settings, f"{p}_api_key", "")

        with pytest.raises(RuntimeError, match="no free-tier API key"):
            nodes._get_llm({"configurable": {"llm_provider": "free"}}, temperature=0.7)

    def test_free_returns_fallback_model(self, monkeypatch):
        monkeypatch.setattr(nodes.settings, "groq_api_key", "k1")

        assert isinstance(
            nodes._get_llm({"configurable": {"llm_provider": "free"}}, temperature=0.7), FallbackChatModel
        )


async def test_node_reports_which_candidate_answered(monkeypatch, base_state, clock):
    model = chain(clock, ("a", failing(rate_limited())), ("b", ok('Nice!\nGRAMMAR: By the way, you could say: "x"')))
    monkeypatch.setattr(nodes, "_get_llm", lambda config, **kw: model)

    out = await llm_response_node(base_state, {})

    assert out["llm_used"] == "b"
    assert out["response_text"] == "Nice!"


def test_cooldowns_are_shared_between_instances():
    # _get_llm builds a new chain for every call; a 429 must be remembered across them.
    from graph.llm_router import COOLDOWNS

    first = FallbackChatModel(candidates=[("a", ok())])
    second = FallbackChatModel(candidates=[("a", ok())])

    assert first.cooldowns is COOLDOWNS
    assert second.cooldowns is COOLDOWNS
