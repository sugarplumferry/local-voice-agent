"""
Unit tests for the pure helpers in routers/ws.py.

What these protect:
  - Long-term memory never stores garbage: JSON parsing of the fact extractor
    is tolerant, and the ADD/SKIP/REPLACE decision defaults to the safe choice.
  - Provider selection never picks a cloud provider without a key.
  - The sentence splitter decides when a sentence is sent to TTS.
"""

import asyncio

import pytest

import routers.ws as ws
from routers.ws import _build_providers, _dedup_decision, _parse_facts_json, _wait_user_silent
from services.speaches import SpeachesService
from services.whisper_stt import WhisperService
from tests.fakes import ScriptedLLM

# ─── Fact JSON parsing ────────────────────────────────────────────────────────


class TestParseFactsJson:
    def test_plain_json(self):
        assert _parse_facts_json('{"facts": ["Learner\'s name is Charlie"]}') == ["Learner's name is Charlie"]

    def test_json_inside_markdown_fence_and_prose(self):
        text = 'Sure! Here you go:\n```json\n{"facts": ["Learner works in Taipei"]}\n```'

        assert _parse_facts_json(text) == ["Learner works in Taipei"]

    def test_empty_list(self):
        assert _parse_facts_json('{"facts": []}') == []

    @pytest.mark.parametrize("text", ["", "no json here", "{not json}", '{"facts": "a string"}', '["a list"]'])
    def test_malformed_input_returns_empty_list(self, text):
        assert _parse_facts_json(text) == []

    def test_non_string_and_blank_entries_are_dropped(self):
        assert _parse_facts_json('{"facts": ["  ok  ", 42, "", null]}') == ["ok"]

    def test_capped_per_turn(self):
        text = '{"facts": ["a1", "a2", "a3", "a4", "a5"]}'

        assert len(_parse_facts_json(text)) == ws.MAX_FACTS_PER_TURN


# ─── Fact dedup decision ─────────────────────────────────────────────────────


class TestDedupDecision:
    @pytest.fixture
    def llm(self, monkeypatch) -> ScriptedLLM:
        fake = ScriptedLLM()
        monkeypatch.setattr(ws, "_get_llm", fake)
        return fake

    async def test_no_existing_facts_adds_without_calling_llm(self, llm):
        assert await _dedup_decision([], "Learner likes jazz", {}) == ("ADD", None)
        assert llm.calls == []

    @pytest.mark.parametrize(
        ("reply", "expected"),
        [
            ("ADD", ("ADD", None)),
            ("SKIP", ("SKIP", None)),
            ("skip", ("SKIP", None)),
            ("REPLACE:2", ("REPLACE", 1)),  # 1-based in the prompt → 0-based index
            ("REPLACE: 1", ("REPLACE", 0)),
            ("REPLACE:9", ("ADD", None)),  # out of range → never overwrite the wrong fact
            ("REPLACE", ("ADD", None)),  # missing index
            ("I think it's new", ("ADD", None)),  # garbage → safe default
        ],
    )
    async def test_llm_reply_is_mapped_to_action(self, llm, reply, expected):
        llm.queue(reply)

        assert await _dedup_decision(["fact one", "fact two"], "candidate", {}) == expected

    async def test_llm_failure_defaults_to_add(self, monkeypatch):
        def broken(config, **kw):
            raise ConnectionError("ollama down")

        monkeypatch.setattr(ws, "_get_llm", broken)

        assert await _dedup_decision(["fact"], "candidate", {}) == ("ADD", None)


class TestExtractAndStoreFacts:
    @pytest.fixture(autouse=True)
    def fake_memory(self, monkeypatch, memory):
        monkeypatch.setattr(ws, "_memory", memory)
        return memory

    async def test_short_turns_are_skipped(self, monkeypatch, memory):
        llm = ScriptedLLM()
        monkeypatch.setattr(ws, "_get_llm", llm)

        await ws._extract_and_store_facts("u1", "Hi!", "Hello!", {})

        assert llm.calls == []

    async def test_new_facts_are_stored(self, monkeypatch, memory):
        llm = ScriptedLLM(['{"facts": ["Learner\'s name is Charlie", "Learner lives in Taipei"]}', "ADD"])
        monkeypatch.setattr(ws, "_get_llm", llm)

        await ws._extract_and_store_facts("u1", "My name is Charlie and I live in Taipei.", "Nice to meet you!", {})

        assert await memory.get_user_facts("u1") == ["Learner's name is Charlie", "Learner lives in Taipei"]

    async def test_replace_updates_fact_in_place(self, monkeypatch, memory):
        await memory.add_user_fact("u1", "Learner is a student")
        llm = ScriptedLLM(['{"facts": ["Learner is a computer science student"]}', "REPLACE:1"])
        monkeypatch.setattr(ws, "_get_llm", llm)

        await ws._extract_and_store_facts("u1", "I study computer science at NTU.", "Cool!", {})

        assert await memory.get_user_facts("u1") == ["Learner is a computer science student"]

    async def test_llm_failure_is_swallowed(self, monkeypatch, memory):
        def broken(config, **kw):
            raise ConnectionError("down")

        monkeypatch.setattr(ws, "_get_llm", broken)

        await ws._extract_and_store_facts("u1", "My name is Charlie, nice to meet you.", "Hi!", {})

        assert await memory.get_user_facts("u1") == []


# ─── Provider selection ──────────────────────────────────────────────────────


class TestBuildProviders:
    def test_defaults_are_all_local(self):
        p = _build_providers({})

        assert isinstance(p["stt"], WhisperService)
        assert isinstance(p["tts"], SpeachesService)
        assert "configurable" not in p["pipeline_config"]

    def test_cloud_choice_without_key_falls_back_to_local(self):
        p = _build_providers({"stt": "openai", "tts": "openai", "llm": "groq", "openai_api_key": "  "})

        assert isinstance(p["stt"], WhisperService)
        assert isinstance(p["tts"], SpeachesService)
        assert "configurable" not in p["pipeline_config"]

    def test_groq_with_key(self):
        p = _build_providers({"llm": "groq", "groq_api_key": "gsk_x", "groq_model": "openai/gpt-oss-120b"})

        cfg = p["pipeline_config"]["configurable"]
        assert cfg == {"llm_provider": "groq", "groq_api_key": "gsk_x", "llm_model": "openai/gpt-oss-120b"}

    def test_openai_with_key(self):
        from services.openai_stt import OpenAISTTService
        from services.openai_tts import OpenAITTSService

        p = _build_providers({"stt": "openai", "tts": "openai", "llm": "openai", "openai_api_key": "sk-x"})

        assert isinstance(p["stt"], OpenAISTTService)
        assert isinstance(p["tts"], OpenAITTSService)
        assert p["pipeline_config"]["configurable"]["llm_provider"] == "openai"


# ─── Sentence boundary (decides when text is sent to TTS) ────────────────────


class TestPopSentences:
    @pytest.mark.parametrize(
        ("buf", "sentences", "rest"),
        [
            ("Hello.", ["Hello."], ""),
            ("Really? Wow!", ["Really?", "Wow!"], ""),
            ('He said "hi." Then', ['He said "hi."'], "Then"),
            ("(It works.) ok", ["(It works.)"], "ok"),
            ("Hello", [], "Hello"),
            ("Hi, how", [], "Hi, how"),
            ("It costs 3.5 million", [], "It costs 3.5 million"),  # no space after the dot
            # Regression: the boundary is in the middle of the buffer, not at its end.
            ("Broken one. Last s", ["Broken one."], "Last s"),
            ("One. Two. Thr", ["One.", "Two."], "Thr"),
        ],
    )
    def test_split(self, buf, sentences, rest):
        assert ws._pop_sentences(buf) == (sentences, rest)


# ─── Waiting for the user to stop talking ────────────────────────────────────


class TestWaitUserSilent:
    async def test_returns_after_grace_period_when_silent(self):
        state = {"user_speaking": False}

        await asyncio.wait_for(_wait_user_silent(state, grace_s=0.1), timeout=1)

    async def test_waits_while_user_is_speaking(self):
        state = {"user_speaking": True}
        task = asyncio.create_task(_wait_user_silent(state, grace_s=0.05))

        await asyncio.sleep(0.2)
        assert not task.done()

        state["user_speaking"] = False
        await asyncio.wait_for(task, timeout=1)

    async def test_is_cancellable(self):
        # Barge-in relies on cancelling a turn that is waiting here.
        task = asyncio.create_task(_wait_user_silent({"user_speaking": True}, grace_s=0.05))
        await asyncio.sleep(0.1)

        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task
