"""
Unit tests for graph/runtime.py — per-turn I/O passed to the graph.

What these protect:
  - Holding the transcript while the user is still talking, and that the
    wait can be cancelled (barge-in depends on it).
  - LLM calls that outlive the graph run get the provider choice but never
    the TurnIO (it holds raw audio and the client connection).
"""

import asyncio

import pytest
from langgraph.runtime import Runtime

from graph.runtime import TurnIO, llm_config, turn_io, wait_user_silent

# ─── Waiting for the user to stop talking ────────────────────────────────────


class TestWaitUserSilent:
    async def test_returns_after_grace_period_when_silent(self):
        state = {"user_speaking": False}

        await asyncio.wait_for(wait_user_silent(state, grace_s=0.1), timeout=1)

    async def test_waits_while_user_is_speaking(self):
        state = {"user_speaking": True}
        task = asyncio.create_task(wait_user_silent(state, grace_s=0.05))

        await asyncio.sleep(0.2)
        assert not task.done()

        state["user_speaking"] = False
        await asyncio.wait_for(task, timeout=1)

    async def test_is_cancellable(self):
        # Barge-in relies on cancelling a turn that is waiting here.
        task = asyncio.create_task(wait_user_silent({"user_speaking": True}, grace_s=0.05))
        await asyncio.sleep(0.1)

        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task


class TestConfigHelpers:
    @pytest.mark.parametrize("runtime", [None, Runtime(context=None)], ids=["direct call", "no context (Studio)"])
    def test_without_a_context_the_turn_is_inert_and_writes_are_dropped(self, runtime):
        turn, write = turn_io(runtime)

        assert turn.audio is None and turn.stt is None and turn.tts is None
        write({"type": "token", "content": "dropped"})  # must not raise

    def test_returns_the_callers_turnio_and_writer(self):
        turn, sent = TurnIO(audio=b"wav"), []

        got, write = turn_io(Runtime(context=turn, stream_writer=sent.append))
        write({"type": "token"})

        assert got is turn and sent == [{"type": "token"}]

    def test_llm_config_keeps_provider_and_drops_internals(self):
        config = {
            "configurable": {
                "llm_provider": "groq",
                "llm_model": "m",
                "__pregel_runtime": object(),
            },
            "callbacks": ["tracer"],
        }

        assert llm_config(config) == {"configurable": {"llm_provider": "groq", "llm_model": "m"}}
