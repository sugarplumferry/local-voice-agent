"""
Per-turn I/O that the graph needs but that must not live in AgentState.

The caller (the /ws handler, /chat) builds one TurnIO per turn and passes it
as config["configurable"]["turn"]. It holds:
  - emit: sends a protocol message ({"type": "token", ...}) to the client
    while a node is still running;
  - the audio bytes and the STT/TTS services picked for this connection;
  - the sentence queue between llm_response_node and tts_node, which run in
    parallel so speech starts while the model is still writing;
  - per-connection state (user_speaking, last_feedback).

Why not state: state is traced to LangSmith (raw audio must not be uploaded)
and should hold plain data. LangGraph leaves objects in configurable out of
trace metadata.

Why emit instead of LangGraph's stream writer: the writer needs contextvars
that async nodes only get on Python 3.11+, and a callback is easier to test.

Without a TurnIO (LangGraph Studio, direct node calls in evals) every node
still runs: nothing is emitted, STT and TTS are skipped.
"""

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from langchain_core.runnables import RunnableConfig

TURN_KEY = "turn"

Emit = Callable[[dict], Awaitable[Any]]


async def _drop(_msg: dict) -> None:
    return None


@dataclass
class TurnIO:
    emit: Emit = _drop
    audio: bytes | None = None
    stt: Any = None  # has transcribe_streaming(bytes, language=) -> async iterator of str
    tts: Any = None  # has text_to_speech(str) -> bytes
    memory: Any = None  # RedisMemory; None → the graph's default instance
    session: dict = field(default_factory=dict)  # per connection: user_speaking, last_feedback
    sentences: asyncio.Queue = field(default_factory=asyncio.Queue)  # str, then None when the reply ends


def get_turn(config: RunnableConfig | None) -> TurnIO:
    turn = ((config or {}).get("configurable") or {}).get(TURN_KEY)
    return turn if turn is not None else TurnIO()


def llm_config(config: RunnableConfig | None) -> RunnableConfig:
    """The provider choice from `config`, without the TurnIO or LangGraph
    internals — for LLM calls that outlive the graph run (fact extraction)."""
    configurable = (config or {}).get("configurable") or {}
    return {"configurable": {k: v for k, v in configurable.items() if k != TURN_KEY and not k.startswith("__")}}


async def wait_user_silent(session: dict, grace_s: float) -> None:
    """Block until session['user_speaking'] has been False for `grace_s`
    consecutive seconds. Polls at 50 ms.

    No overall timeout — if the user genuinely never stops, the escape hatch
    is the barge-in path: a new utterance arriving cancels the turn, and the
    await-sleep below makes the cancellation cooperative."""
    silent_since: float | None = None
    while True:
        if session.get("user_speaking"):
            silent_since = None
        elif silent_since is None:
            silent_since = time.monotonic()
        elif time.monotonic() - silent_since >= grace_s:
            return
        await asyncio.sleep(0.05)
