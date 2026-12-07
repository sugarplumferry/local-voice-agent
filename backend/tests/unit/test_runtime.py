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

from graph.runtime import TURN_KEY, TurnIO, get_turn, llm_config, wait_user_silent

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
    def test_get_turn_without_turnio_gives_an_inert_default(self):
        turn = get_turn({})

        assert turn.audio is None and turn.stt is None and turn.tts is None

    def test_get_turn_returns_the_callers_turnio(self):
        turn = TurnIO(audio=b"wav")

        assert get_turn({"configurable": {TURN_KEY: turn}}) is turn

    def test_llm_config_keeps_provider_and_drops_turn_and_internals(self):
        config = {
            "configurable": {
                "llm_provider": "groq",
                "llm_model": "m",
                TURN_KEY: TurnIO(),
                "__pregel_runtime": object(),
            },
            "callbacks": ["tracer"],
        }

        assert llm_config(config) == {"configurable": {"llm_provider": "groq", "llm_model": "m"}}
