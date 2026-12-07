"""
The graph run with no TurnIO context — how LangGraph Studio runs it (text in,
no microphone or speaker). Every node must still run: the reply and the
correction still stream (Studio shows them live), STT and TTS are skipped,
the turn is saved.
"""

import pytest

from graph.pipeline import UndeclaredStateKey, build_pipeline, pipeline
from graph.state import AgentState, new_turn_state
from tests.fakes import ScriptedLLM


@pytest.fixture
def llm(monkeypatch, memory) -> ScriptedLLM:
    async def no_facts(*args, **kwargs):
        pass

    scripted = ScriptedLLM()
    monkeypatch.setattr("graph.nodes._get_llm", scripted)
    monkeypatch.setattr("graph.nodes._memory", memory)
    monkeypatch.setattr("graph.facts.extract_and_store_facts", no_facts)
    return scripted


async def test_text_in_turn_runs_without_a_context(llm, memory):
    llm.queue('Nice!\nGRAMMAR: By the way, you could say: "I go to school."')

    chunks = [
        c
        async for c in pipeline.astream(
            new_turn_state("studio", "studio", current_input="I goes to school."), stream_mode=["custom", "values"]
        )
    ]

    streamed = [c for mode, c in chunks if mode == "custom"]
    assert "".join(m["content"] for m in streamed if m["type"] == "token") == "Nice!"
    assert {m["type"] for m in streamed} == {"token", "feedback"}  # no transcript, no audio
    final = chunks[-1][1]
    assert final["response_text"] == "Nice!"
    assert final["feedback_text"] == 'By the way, you could say: "I go to school."'
    assert [m["content"] for m in await memory.get_messages("studio")] == ["I goes to school.", "Nice!"]


def test_initial_state_sets_every_declared_field():
    # LangGraph drops input keys AgentState doesn't declare, without an error.
    assert set(new_turn_state("s", "u")) == set(AgentState.__annotations__)


async def test_a_node_writing_an_undeclared_field_fails_loudly(llm, monkeypatch):
    # The real past mistake (d0de06b): user_facts was used but not declared in AgentState,
    # so LangGraph dropped it and the model never saw the facts.
    declared = {k: v for k, v in AgentState.__annotations__.items() if k != "user_facts"}
    monkeypatch.setattr(AgentState, "__annotations__", declared)
    llm.queue("Nice!")

    with pytest.raises(UndeclaredStateKey, match=r"load_context_node returned \['user_facts'\]"):
        await build_pipeline().ainvoke(new_turn_state("studio", "studio", current_input="Hi."))
