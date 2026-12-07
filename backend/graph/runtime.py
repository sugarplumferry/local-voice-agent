"""
Per-turn I/O that the graph needs but that must not live in AgentState.

The caller (the /ws handler, /chat) builds one TurnIO per turn and passes it
as the LangGraph run context: `pipeline.astream(state, config, context=turn)`.
Nodes read it from `runtime.context`. It holds:
  - the audio bytes and the STT/TTS services picked for this connection;
  - the sentence queue between llm_response_node and tts_node, which run in
    parallel so speech starts while the model is still writing;
  - per-connection state (user_speaking, last_feedback), which the websocket
    loop updates while the graph is running;
  - the turn's timeline: seconds from the moment the learner's audio reached
    the server to each milestone (see TurnIO.mark). save_turn_node copies it
    into state, so it is traced and the trace review can show where the time
    between "learner stopped talking" and "first audio" went.

Nodes send protocol messages ({"type": "token", ...}) to the client with
`runtime.stream_writer`; the caller reads them with stream_mode="custom".
The writer needs contextvars that async nodes only get on Python 3.11+.

Why not state: state is traced to LangSmith (raw audio must not be uploaded),
should hold plain data, and is a snapshot (session changes made by the
websocket loop mid-run would not be seen). Parallel nodes also cannot see
each other's state updates until both finish, so the sentence queue can't
live there either.

Without a context (LangGraph Studio, direct node calls in evals) every node
still runs: STT and TTS are skipped. In Studio the token / feedback messages
still stream (Studio shows custom stream events); a direct node call outside
a graph has no writer, so they are dropped.
"""

import asyncio
import sys
import time
from dataclasses import dataclass, field
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from langgraph.types import StreamWriter

if sys.version_info < (3, 11):  # noqa: UP036 # pragma: no cover — the guard is for a local 3.10 venv
    # Otherwise the first streamed message fails with LangGraph's
    # "Called get_config outside of a runnable context".
    raise RuntimeError("Python 3.11+ is required: async nodes use LangGraph's stream writer (contextvars).")


@dataclass
class TurnIO:
    audio: bytes | None = None
    stt: Any = None  # has transcribe_streaming(bytes, language=) -> async iterator of str
    tts: Any = None  # has text_to_speech(str) -> bytes
    memory: Any = None  # RedisMemory; None → the graph's default instance
    session: dict = field(default_factory=dict)  # per connection: user_speaking, last_feedback
    sentences: asyncio.Queue = field(default_factory=asyncio.Queue)  # str, then None when the reply ends
    started_at: float | None = None  # time.perf_counter() when the audio / text arrived; None = no timeline
    timeline: dict[str, float] = field(default_factory=dict)

    def mark(self, milestone: str) -> None:
        """Record when `milestone` first happened, in seconds since started_at.
        Only the first call per name counts. No-op without started_at (Studio,
        direct node calls)."""
        if self.started_at is not None and milestone not in self.timeline:
            self.timeline[milestone] = round(time.perf_counter() - self.started_at, 3)


def _drop(_msg: Any) -> None:
    return None


def turn_io(runtime: Runtime[TurnIO] | None) -> tuple[TurnIO, StreamWriter]:
    """The caller's TurnIO and the writer that streams messages to it. Without
    a context (Studio) an inert TurnIO; for a direct node call outside a graph
    (runtime None) also a writer that drops everything."""
    if runtime is None:
        return TurnIO(), _drop
    return (runtime.context if runtime.context is not None else TurnIO()), runtime.stream_writer


def llm_config(config: RunnableConfig | None) -> RunnableConfig:
    """The provider choice from `config`, without LangGraph internals — for LLM
    calls that outlive the graph run (fact extraction)."""
    configurable = (config or {}).get("configurable") or {}
    return {"configurable": {k: v for k, v in configurable.items() if not k.startswith("__")}}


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
