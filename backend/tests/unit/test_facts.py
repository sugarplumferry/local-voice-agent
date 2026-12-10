"""
Unit tests for graph/facts.py — long-term facts about the learner.

What these protect:
  - Long-term memory never stores garbage: JSON parsing of the fact extractor
    is tolerant, and the ADD/SKIP/REPLACE decision defaults to the safe choice.
  - A failing LLM never breaks a turn (extraction runs in the background).
"""

import pytest

import graph.facts as facts
import graph.nodes as nodes
from graph.facts import dedup_decision, parse_facts_json
from tests.fakes import ScriptedLLM

# ─── Fact JSON parsing ────────────────────────────────────────────────────────


class TestParseFactsJson:
    def test_plain_json(self):
        assert parse_facts_json('{"facts": ["Learner\'s name is Charlie"]}') == ["Learner's name is Charlie"]

    def test_json_inside_markdown_fence_and_prose(self):
        text = 'Sure! Here you go:\n```json\n{"facts": ["Learner works in Taipei"]}\n```'

        assert parse_facts_json(text) == ["Learner works in Taipei"]

    def test_empty_list(self):
        assert parse_facts_json('{"facts": []}') == []

    @pytest.mark.parametrize("text", ["", "no json here", "{not json}", '{"facts": "a string"}', '["a list"]'])
    def test_malformed_input_returns_empty_list(self, text):
        assert parse_facts_json(text) == []

    def test_non_string_and_blank_entries_are_dropped(self):
        assert parse_facts_json('{"facts": ["  ok  ", 42, "", null]}') == ["ok"]

    def test_capped_per_turn(self):
        text = '{"facts": ["a1", "a2", "a3", "a4", "a5"]}'

        assert len(parse_facts_json(text)) == facts.MAX_FACTS_PER_TURN


# ─── Fact dedup decision ─────────────────────────────────────────────────────


class TestDedupDecision:
    @pytest.fixture
    def llm(self, monkeypatch) -> ScriptedLLM:
        fake = ScriptedLLM()
        monkeypatch.setattr(nodes, "_get_llm", fake)
        return fake

    async def test_no_existing_facts_adds_without_calling_llm(self, llm):
        assert await dedup_decision([], "Learner likes jazz", {}) == ("ADD", None)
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

        assert await dedup_decision(["fact one", "fact two"], "candidate", {}) == expected

    async def test_llm_failure_defaults_to_add(self, monkeypatch):
        def broken(config, **kw):
            raise ConnectionError("ollama down")

        monkeypatch.setattr(nodes, "_get_llm", broken)

        assert await dedup_decision(["fact"], "candidate", {}) == ("ADD", None)


class TestExtractAndStoreFacts:
    async def test_short_turns_are_skipped(self, monkeypatch, memory):
        llm = ScriptedLLM()
        monkeypatch.setattr(nodes, "_get_llm", llm)

        await facts.extract_and_store_facts("u1", "Hi!", "Hello!", {}, memory=memory)

        assert llm.calls == []

    async def test_a_short_introduction_is_not_skipped(self, monkeypatch, memory):
        # The learner said "Hi, I'm Leo." on its own and the name was never stored.
        monkeypatch.setattr(nodes, "_get_llm", ScriptedLLM(['{"facts": ["Learner\'s name is Leo"]}']))

        await facts.extract_and_store_facts("u1", "I'm Leo.", "Nice to meet you, Leo!", {}, memory=memory)

        assert await memory.get_user_facts("u1") == ["Learner's name is Leo"]

    async def test_an_unreadable_extraction_is_logged(self, monkeypatch, memory, caplog):
        # It used to return [] silently, so "memory stores nothing" left no trace in the logs.
        monkeypatch.setattr(nodes, "_get_llm", ScriptedLLM(["Sure! The learner is called Leo."]))

        await facts.extract_and_store_facts("u1", "I'm Leo, nice to meet you.", "Hi Leo!", {}, memory=memory)

        assert "Fact extraction returned no JSON" in caplog.text
        assert "Sure! The learner is called Leo." in caplog.text

    async def test_new_facts_are_stored(self, monkeypatch, memory):
        llm = ScriptedLLM(['{"facts": ["Learner\'s name is Charlie", "Learner lives in Taipei"]}', "ADD"])
        monkeypatch.setattr(nodes, "_get_llm", llm)

        await facts.extract_and_store_facts(
            "u1", "My name is Charlie and I live in Taipei.", "Nice to meet you!", {}, memory=memory
        )

        assert await memory.get_user_facts("u1") == ["Learner's name is Charlie", "Learner lives in Taipei"]

    async def test_replace_updates_fact_in_place(self, monkeypatch, memory):
        await memory.add_user_fact("u1", "Learner is a student")
        llm = ScriptedLLM(['{"facts": ["Learner is a computer science student"]}', "REPLACE:1"])
        monkeypatch.setattr(nodes, "_get_llm", llm)

        await facts.extract_and_store_facts("u1", "I study computer science at NTU.", "Cool!", {}, memory=memory)

        assert await memory.get_user_facts("u1") == ["Learner is a computer science student"]

    async def test_llm_failure_is_swallowed(self, monkeypatch, memory):
        def broken(config, **kw):
            raise ConnectionError("down")

        monkeypatch.setattr(nodes, "_get_llm", broken)

        await facts.extract_and_store_facts("u1", "My name is Charlie, nice to meet you.", "Hi!", {}, memory=memory)

        assert await memory.get_user_facts("u1") == []
