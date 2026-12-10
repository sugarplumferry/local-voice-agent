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
from langgraph.graph import END
from langgraph.runtime import Runtime

import graph.nodes as nodes
from graph.nodes import (
    GRAMMAR_MARKER,
    _build_chat_messages,
    _classify_llm_error,
    _get_llm,
    after_transcribe,
    llm_response_node,
    load_context_node,
    save_turn_node,
    transcribe_node,
    tts_node,
)
from graph.runtime import TurnIO
from tests.fakes import FakeSTT, FakeTTS, FlakyStreamLLM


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
        # ReplyStreamer holds back len(GRAMMAR_MARKER)-1 chars while streaming
        # and SYSTEM_PROMPT asks for this exact line format.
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

    async def test_a_cancelled_turn_is_not_logged_as_an_llm_failure(self, monkeypatch, base_state, caplog):
        # Barge-in and "the learner went on talking" cancel the turn. That is
        # normal, so it must not show up as ERROR in the backend log.
        llm = FlakyStreamLLM([asyncio.CancelledError(), "never reached"])
        use_llm(monkeypatch, llm)

        with pytest.raises(asyncio.CancelledError):
            await llm_response_node(base_state, {})
        assert llm.attempts == 1
        assert [r for r in caplog.records if r.levelname in ("ERROR", "WARNING")] == []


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

        assert "from earlier conversations:" not in system

    def test_without_memories_the_agent_is_told_not_to_guess(self, base_state):
        # Recorded 2026-12-11 with nothing stored: "Do you remember my dog's name?" got
        # "Of course! Your dog is Max, right?" and "I think your name is Alex". The live
        # check is evals/memory_probe.py; this keeps the instruction from being dropped.
        system = _build_chat_messages(base_state)[0].content

        assert "say you don't remember" in system and "Never guess" in system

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


# ─── Nodes that talk to the client through TurnIO ─────────────────────────────


def turn_with(**kw) -> tuple[TurnIO, list[dict], Runtime]:
    """A TurnIO, the list of messages the node writes, and the LangGraph
    Runtime that carries both (what the graph passes to a node)."""
    sent: list[dict] = []
    turn = TurnIO(**kw)
    return turn, sent, Runtime(context=turn, stream_writer=sent.append)


def drain(q: asyncio.Queue) -> list:
    out = []
    while not q.empty():
        out.append(q.get_nowait())
    return out


class TestTranscribeNode:
    async def test_text_in_mode_skips_stt(self, base_state):
        # Studio and /chat give the text directly; there is no audio.
        out = await transcribe_node(base_state, {})

        assert out == {"current_input": "I goes to school yesterday."}

    async def test_streams_segments_then_the_final_transcript(self, base_state):
        base_state["current_input"] = ""
        _, sent, rt = turn_with(audio=b"I went|to school.", stt=FakeSTT())

        out = await transcribe_node(base_state, {}, rt)

        assert sent == [
            {"type": "transcript_update", "text": "I went"},
            {"type": "transcript_update", "text": "I went to school."},
            {"type": "transcript", "text": "I went to school."},
        ]
        assert out["current_input"] == "I went to school."
        assert "transcribe_node" in out["node_timings"]

    async def test_silence_ends_the_turn(self, base_state):
        base_state["current_input"] = ""
        _, sent, rt = turn_with(audio=b"<silence>", stt=FakeSTT())

        out = await transcribe_node(base_state, {}, rt)

        assert sent == []
        assert after_transcribe({**base_state, **out}) == END


class TestLoadContextNode:
    async def test_loads_history_for_the_session_and_facts_for_the_user(self, base_state, memory):
        await memory.add_turn("pytest-session", "My name is Charlie.", "Hi Charlie!")
        await memory.add_user_fact("pytest-user", "Learner's name is Charlie")
        _, _, rt = turn_with(memory=memory)

        out = await load_context_node(base_state, {}, rt)

        assert [m["content"] for m in out["messages"]] == ["My name is Charlie.", "Hi Charlie!"]
        assert out["user_facts"] == ["Learner's name is Charlie"]


class TestLLMNodeStreaming:
    async def test_reply_is_emitted_and_sentences_are_queued_for_tts(self, monkeypatch, base_state):
        use_llm(monkeypatch, FlakyStreamLLM(['Nice! What did you study?\nGRAMMAR: Say "I went".']))
        turn, sent, rt = turn_with()

        await llm_response_node(base_state, {}, rt)

        assert "".join(m["content"] for m in sent if m["type"] == "token") == "Nice! What did you study?"
        assert [m for m in sent if m["type"] == "feedback"] == [{"type": "feedback", "content": 'Say "I went".'}]
        assert drain(turn.sentences) == ["Nice!", "What did you study?", None]

    async def test_tts_is_released_when_the_llm_fails(self, monkeypatch, base_state):
        # tts_node runs in parallel and waits on the queue; it must not hang.
        use_llm(monkeypatch, FlakyStreamLLM([HTTPError(401)]))
        turn, _, rt = turn_with()

        with pytest.raises(HTTPError):
            await llm_response_node(base_state, {}, rt)

        assert drain(turn.sentences) == [None]

    async def test_a_correction_repeated_in_the_next_turn_is_not_sent_again(self, monkeypatch, base_state):
        raw = 'Okay.\nGRAMMAR: Say "I went".'
        turn, sent, rt = turn_with()

        for _ in range(2):
            use_llm(monkeypatch, FlakyStreamLLM([raw]))
            await llm_response_node(base_state, {}, rt)

        assert len([m for m in sent if m["type"] == "feedback"]) == 1


class TestTTSNode:
    async def test_without_a_tts_service_is_a_noop(self, base_state):
        assert await tts_node(base_state) == {}

    async def test_speaks_queued_sentences_in_order_until_the_end_marker(self, base_state):
        tts = FakeTTS()
        turn, sent, rt = turn_with(tts=tts)
        for item in ["One.", "Two.", None]:
            turn.sentences.put_nowait(item)

        out = await tts_node(base_state, rt)

        assert tts.spoken == ["One.", "Two."]
        assert [base64.b64decode(m["content"]) for m in sent] == [b"wav:One.", b"wav:Two."]
        assert "tts_node" in out["node_timings"]

    async def test_a_failed_sentence_is_skipped(self, base_state):
        tts = FakeTTS()
        turn, sent, rt = turn_with(tts=tts)
        for item in ["Broken <tts-fail>.", "Fine.", None]:
            turn.sentences.put_nowait(item)

        await tts_node(base_state, rt)

        assert tts.spoken == ["Fine."]
        assert len(sent) == 1


class TestSaveTurnNode:
    @pytest.fixture
    def extract_calls(self, monkeypatch) -> list:
        calls: list = []

        async def fake_extract(*args, **kwargs):
            calls.append(args)

        monkeypatch.setattr("graph.facts.extract_and_store_facts", fake_extract)
        return calls

    async def test_saves_the_turn_and_starts_fact_extraction(self, base_state, memory, extract_calls):
        base_state["response_text"] = "Nice!"
        _, _, rt = turn_with(memory=memory)

        await save_turn_node(base_state, {}, rt)
        await asyncio.sleep(0)  # let the background task start

        assert [m["content"] for m in await memory.get_messages("pytest-session")] == [
            "I goes to school yesterday.",
            "Nice!",
        ]
        assert extract_calls[0][:3] == ("pytest-user", "I goes to school yesterday.", "Nice!")

    async def test_nothing_is_saved_without_a_reply(self, base_state, memory, extract_calls):
        _, _, rt = turn_with(memory=memory)

        await save_turn_node(base_state, {}, rt)

        assert await memory.get_messages("pytest-session") == []
        assert extract_calls == []


class TestLearnerTalkingAgain:
    """The learner paused, the browser sent the first half, and they went on. Nothing
    may reach them until they stop: once the agent speaks, the second half becomes a
    new turn (frontend TurnTracker) and the whole sentence is never answered."""

    async def test_first_audio_waits_until_the_learner_stops(self, base_state):
        turn, sent, rt = turn_with(tts=FakeTTS(), session={"user_speaking": True})
        for s in ["Sounds fun.", "Tell me more.", None]:
            turn.sentences.put_nowait(s)

        task = asyncio.create_task(tts_node(base_state, rt))
        await asyncio.sleep(0.5)
        assert sent == []  # synthesized, but held

        turn.session["user_speaking"] = False
        await asyncio.wait_for(task, 2)
        assert [m["type"] for m in sent] == ["audio", "audio"]

    async def test_feedback_waits_until_the_learner_stops(self, monkeypatch, base_state):
        use_llm(monkeypatch, FlakyStreamLLM(['Nice!\nGRAMMAR: Say "I went".']))
        turn, sent, rt = turn_with(session={"user_speaking": True})

        task = asyncio.create_task(llm_response_node(base_state, {}, rt))
        await asyncio.sleep(0.5)
        assert not [m for m in sent if m["type"] == "feedback"]

        turn.session["user_speaking"] = False
        await asyncio.wait_for(task, 2)
        assert [m for m in sent if m["type"] == "feedback"] == [{"type": "feedback", "content": 'Say "I went".'}]

    async def test_audio_is_not_held_once_the_agent_has_spoken(self, base_state):
        # Talking over the agent is barge-in: the browser cuts it off; the server keeps going.
        turn, sent, rt = turn_with(tts=FakeTTS())
        turn.sentences.put_nowait("Sounds fun.")
        task = asyncio.create_task(tts_node(base_state, rt))
        await asyncio.sleep(0.05)
        turn.session["user_speaking"] = True
        turn.sentences.put_nowait("Tell me more.")
        turn.sentences.put_nowait(None)
        await asyncio.wait_for(task, 1)
        assert [m["type"] for m in sent] == ["audio", "audio"]
