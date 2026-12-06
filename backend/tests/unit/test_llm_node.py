"""
Unit tests for graph/nodes.py — the LLM reply node and its helpers.

What these protect:
  - The GRAMMAR marker contract: the reply and the correction are split correctly.
  - Retry policy: transient errors are retried, auth/bad-request errors are not.
  - Prompt assembly: system prompt, learner facts, history and the new input,
    in that order.
  - Provider selection, including the gpt-oss reasoning-token headroom fix.
"""

import asyncio
import base64

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

import graph.nodes as nodes
from graph.nodes import (
    GRAMMAR_MARKER,
    _build_chat_messages,
    _classify_llm_error,
    _get_llm,
    llm_response_node,
    transcribe_node,
    tts_node,
)
from tests.fakes import FlakyStreamLLM


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    """Retries would otherwise sleep 0.5 s, 1 s, ... per test."""
    monkeypatch.setattr(nodes, "LLM_BACKOFF_BASE_SEC", 0)


def use_llm(monkeypatch, llm) -> None:
    monkeypatch.setattr(nodes, "_get_llm", lambda config, **kw: llm)


class HTTPError(Exception):
    """Mimics SDK exceptions that carry an HTTP status code."""

    def __init__(self, status_code: int, msg: str = "") -> None:
        super().__init__(msg or f"HTTP {status_code}")
        self.status_code = status_code


# ─── Grammar marker split ─────────────────────────────────────────────────────


class TestGrammarMarkerSplit:
    async def test_reply_without_marker_has_no_feedback(self, monkeypatch, base_state):
        use_llm(monkeypatch, FlakyStreamLLM(["Sounds fun! What did you learn?"]))

        out = await llm_response_node(base_state, {})

        assert out["response_text"] == "Sounds fun! What did you learn?"
        assert out["feedback_text"] is None
        assert out["grammar_error"] is False

    async def test_reply_with_marker_is_split_into_reply_and_feedback(self, monkeypatch, base_state):
        raw = 'Nice! What subject?\nGRAMMAR: By the way, you could say: "I went to school yesterday."'
        use_llm(monkeypatch, FlakyStreamLLM([raw]))

        out = await llm_response_node(base_state, {})

        assert out["response_text"] == "Nice! What subject?"
        assert out["feedback_text"] == 'By the way, you could say: "I went to school yesterday."'
        assert out["grammar_error"] is True
        assert "GRAMMAR" not in out["response_text"]

    async def test_marker_without_leading_newline_is_not_a_marker(self, monkeypatch, base_state):
        # The contract is "\nGRAMMAR:". A mid-sentence mention must stay in the reply.
        use_llm(monkeypatch, FlakyStreamLLM(["We could talk about GRAMMAR: tenses are fun."]))

        out = await llm_response_node(base_state, {})

        assert out["feedback_text"] is None
        assert "GRAMMAR: tenses" in out["response_text"]

    async def test_timing_is_recorded_and_previous_timings_kept(self, monkeypatch, base_state):
        base_state["node_timings"] = {"transcribe_node": 0.12}
        use_llm(monkeypatch, FlakyStreamLLM(["Hi!"]))

        out = await llm_response_node(base_state, {})

        assert out["node_timings"]["transcribe_node"] == 0.12
        assert out["node_timings"]["llm_response_node"] >= 0

    def test_marker_constant_starts_with_newline(self):
        # ws.py holds back len(GRAMMAR_MARKER)-1 chars while streaming; both
        # sides rely on this exact value.
        assert GRAMMAR_MARKER == "\nGRAMMAR:"


# ─── Retry policy ─────────────────────────────────────────────────────────────


class TestRetryPolicy:
    async def test_transient_error_is_retried_then_succeeds(self, monkeypatch, base_state):
        llm = FlakyStreamLLM([ConnectionError("reset by peer"), "Hello again!"])
        use_llm(monkeypatch, llm)

        out = await llm_response_node(base_state, {})

        assert llm.attempts == 2
        assert out["response_text"] == "Hello again!"

    async def test_rate_limit_is_retried(self, monkeypatch, base_state):
        llm = FlakyStreamLLM([HTTPError(429), "OK!"])
        use_llm(monkeypatch, llm)

        out = await llm_response_node(base_state, {})

        assert llm.attempts == 2
        assert out["response_text"] == "OK!"

    async def test_auth_error_is_not_retried(self, monkeypatch, base_state):
        llm = FlakyStreamLLM([HTTPError(401, "invalid api key"), "never reached"])
        use_llm(monkeypatch, llm)

        with pytest.raises(HTTPError):
            await llm_response_node(base_state, {})
        assert llm.attempts == 1

    async def test_gives_up_after_max_attempts(self, monkeypatch, base_state):
        errors = [ConnectionError(f"fail {i}") for i in range(nodes.LLM_MAX_ATTEMPTS)]
        llm = FlakyStreamLLM(errors)
        use_llm(monkeypatch, llm)

        with pytest.raises(ConnectionError):
            await llm_response_node(base_state, {})
        assert llm.attempts == nodes.LLM_MAX_ATTEMPTS


class TestClassifyLLMError:
    @pytest.mark.parametrize(
        ("exc", "expected"),
        [
            (HTTPError(429), "rate_limit"),
            (Exception("Rate limit reached for model"), "rate_limit"),
            (Exception("429 Too Many Requests"), "rate_limit"),
            (HTTPError(401), "hard"),
            (HTTPError(400), "hard"),
            (HTTPError(404), "hard"),
            (asyncio.CancelledError(), "hard"),
            (HTTPError(500), "transient"),
            (HTTPError(503), "transient"),
            (TimeoutError("read timed out"), "transient"),
            (Exception("tool_use_failed"), "transient"),
        ],
    )
    def test_classification(self, exc, expected):
        assert _classify_llm_error(exc) == expected


# ─── Prompt assembly ──────────────────────────────────────────────────────────


class TestBuildChatMessages:
    def test_order_is_system_history_then_current_input(self, base_state):
        base_state["messages"] = [
            {"role": "user", "content": "Hi there"},
            {"role": "assistant", "content": "Hello!"},
        ]

        msgs = _build_chat_messages(base_state)

        assert [type(m) for m in msgs] == [SystemMessage, HumanMessage, AIMessage, HumanMessage]
        assert msgs[1].content == "Hi there"
        assert msgs[2].content == "Hello!"
        assert msgs[-1].content == base_state["current_input"]

    def test_system_prompt_describes_grammar_marker_format(self, base_state):
        system = _build_chat_messages(base_state)[0].content

        assert "GRAMMAR:" in system

    def test_user_facts_are_injected_into_system_prompt(self, base_state):
        base_state["user_facts"] = ["Learner's name is Charlie", "Learner is preparing for IELTS"]

        system = _build_chat_messages(base_state)[0].content

        assert "- Learner's name is Charlie" in system
        assert "- Learner is preparing for IELTS" in system

    def test_no_facts_section_when_user_has_no_facts(self, base_state):
        system = _build_chat_messages(base_state)[0].content

        assert "What I remember about this learner" not in system

    def test_unknown_roles_are_ignored(self, base_state):
        base_state["messages"] = [{"role": "system", "content": "injected"}]

        msgs = _build_chat_messages(base_state)

        assert all(m.content != "injected" for m in msgs)


# ─── Provider selection ──────────────────────────────────────────────────────


class TestGetLLM:
    def test_default_is_local_ollama(self):
        from langchain_ollama import ChatOllama

        llm = _get_llm({}, temperature=0.7)

        assert isinstance(llm, ChatOllama)

    def test_groq_reasoning_model_gets_token_headroom(self):
        # Regression: max_tokens also counts reasoning tokens on Groq, so a cap
        # of 20 used to be spent entirely on thinking → empty answer.
        cfg = {"configurable": {"llm_provider": "groq", "groq_api_key": "x", "llm_model": "openai/gpt-oss-20b"}}

        llm = _get_llm(cfg, temperature=0, num_predict=20)

        assert llm.max_tokens == 20 + 512
        assert llm.reasoning_effort == "low"

    def test_groq_non_reasoning_model_keeps_exact_cap(self):
        cfg = {"configurable": {"llm_provider": "groq", "groq_api_key": "x", "llm_model": "llama-3.3-70b-versatile"}}

        llm = _get_llm(cfg, temperature=0, num_predict=20)

        assert llm.max_tokens == 20

    def test_openai_provider(self):
        from langchain_openai import ChatOpenAI

        cfg = {"configurable": {"llm_provider": "openai", "openai_api_key": "sk-test", "llm_model": "gpt-4o-mini"}}

        llm = _get_llm(cfg, temperature=0.2, num_predict=50)

        assert isinstance(llm, ChatOpenAI)
        assert llm.max_tokens == 50


# ─── transcribe_node / tts_node ───────────────────────────────────────────────


class TestTranscribeNode:
    async def test_records_timing_only(self, base_state):
        out = await transcribe_node(base_state)

        assert list(out) == ["node_timings"]
        assert out["node_timings"]["transcribe_node"] >= 0

    async def test_keeps_timing_measured_outside_the_graph(self, base_state):
        # ws.py runs STT itself and passes the real duration in.
        base_state["node_timings"] = {"transcribe_node": 0.8}

        assert await transcribe_node(base_state) == {}


class TestTTSNode:
    async def test_skip_tts_is_a_noop(self, mocker, base_state):
        tts = mocker.patch.object(nodes._speaches, "text_to_speech")
        base_state.update(skip_tts=True, response_text="Hello")

        out = await tts_node(base_state)

        assert out == {"audio_output": None}
        tts.assert_not_called()

    async def test_produces_base64_audio(self, mocker, base_state):
        mocker.patch.object(nodes._speaches, "text_to_speech", return_value=b"fake-wav")
        base_state["response_text"] = "Hello there!"

        out = await tts_node(base_state)

        assert base64.b64decode(out["audio_output"]) == b"fake-wav"
        assert "tts_node" in out["node_timings"]

    async def test_tts_failure_degrades_to_no_audio(self, mocker, base_state):
        mocker.patch.object(nodes._speaches, "text_to_speech", side_effect=RuntimeError("TTS down"))
        base_state["response_text"] = "Hello!"

        out = await tts_node(base_state)

        assert out["audio_output"] is None
        assert "tts_node" in out["node_timings"]
