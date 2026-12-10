"""
Test doubles for the system's external boundaries (STT, TTS, LLM).

Rule of thumb for this suite: fake only what talks to the outside world
(Whisper, Speaches, Ollama/OpenAI/Groq, Redis). Our own code runs for real,
so tests check behaviour, not which internal function was called.
"""

import asyncio
import time
from collections.abc import Iterator
from typing import Any, ClassVar

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGenerationChunk


class FakeSTT:
    """Speech-to-text fake. The "audio" bytes ARE the transcript, with a few
    control prefixes:

      b"<silence>"     → yields nothing (Whisper heard no speech)
      b"<error>"       → raises, like a broken model
      b"slow:<text>"   → waits 1 s before yielding (to test barge-in)
      b"a|b|c"         → yields three segments "a", " b", " c"
    """

    def __init__(self) -> None:
        self.cancelled: list[bytes] = []

    async def transcribe_streaming(self, audio_bytes: bytes, language: str | None = None):
        text = audio_bytes.decode()
        if text == "<silence>":
            return
        if text == "<error>":
            raise RuntimeError("whisper exploded")
        try:
            if text.startswith("slow:"):
                text = text[len("slow:") :]
                await asyncio.sleep(1.0)
            for i, seg in enumerate(text.split("|")):
                yield seg if i == 0 else " " + seg
        except asyncio.CancelledError:
            self.cancelled.append(audio_bytes)
            raise


class FakeTTS:
    """Text-to-speech fake. Records every sentence it was asked to speak.
    A sentence containing "<tts-fail>" raises; one containing "<slow-tts>"
    takes 2 s (to test barge-in while the reply is being spoken)."""

    def __init__(self) -> None:
        self.spoken: list[str] = []
        self.cancelled: list[str] = []

    async def text_to_speech(self, text: str) -> bytes:
        if "<tts-fail>" in text:
            raise RuntimeError("tts down")
        if "<slow-tts>" in text:
            try:
                await asyncio.sleep(2.0)
            except asyncio.CancelledError:
                self.cancelled.append(text)
                raise
        self.spoken.append(text)
        return b"wav:" + text.encode()


class RecordingChatModel(GenericFakeChatModel):
    """LangChain's fake chat model (streams word by word and fires the real
    callbacks, so astream_events behaves like a real model) plus a record of
    the prompts it received.

    "<pause>" in a reply waits PAUSE_S before the rest is streamed and is not
    part of the reply text ("Nice one. <pause>What else?" → "Nice one. What else?").
    Use it to see what reaches the client while the model is still writing."""

    PAUSE: ClassVar[str] = "<pause>"
    PAUSE_S: ClassVar[float] = 1.0
    inbox: ClassVar[list[list[BaseMessage]]] = []

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        type(self).inbox.append(messages)
        for chunk in super()._stream(messages, stop=stop, run_manager=run_manager, **kwargs):
            if self.PAUSE in chunk.text:
                # Sync on purpose: LangChain runs a sync _stream in a worker thread,
                # one chunk at a time, so this doesn't block the event loop.
                time.sleep(self.PAUSE_S)
                chunk = ChatGenerationChunk(
                    message=AIMessageChunk(content=chunk.text.replace(self.PAUSE, ""), id=chunk.message.id)
                )
            yield chunk


class ScriptedLLM:
    """Drop-in replacement for graph.nodes._get_llm.

    Each call returns a fresh fake model that will answer with the next reply
    from `replies`. Prompts are recorded in `.prompts` (one list per call)."""

    def __init__(self, replies: list[str] | None = None) -> None:
        self.replies: list[str] = list(replies or [])
        self.prompts = RecordingChatModel.inbox
        self.prompts.clear()
        self.calls: list[dict[str, Any]] = []

    def queue(self, *replies: str) -> None:
        self.replies.extend(replies)

    def __call__(self, config, **kwargs):
        self.calls.append(kwargs)
        if not self.replies:
            raise AssertionError("ScriptedLLM ran out of replies — the test made more LLM calls than expected")
        reply = self.replies.pop(0)
        messages: Iterator[AIMessage] = iter([AIMessage(content=reply)])
        return RecordingChatModel(messages=messages)


class FlakyStreamLLM:
    """Minimal object with `.astream()` for unit-testing retry logic.

    `outcomes` is consumed one per attempt: an Exception is raised,
    a str is streamed back in two chunks."""

    class _Chunk:
        def __init__(self, content: str) -> None:
            self.content = content

    def __init__(self, outcomes: list[BaseException | str]) -> None:
        self.outcomes = list(outcomes)
        self.attempts = 0

    async def astream(self, messages, config=None):
        self.attempts += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        half = len(outcome) // 2
        for part in (outcome[:half], outcome[half:]):
            yield self._Chunk(part)


class FakeAPIError(Exception):
    """Looks like an SDK HTTP error (openai/groq expose `status_code`)."""

    def __init__(self, status_code: int, message: str = "") -> None:
        super().__init__(f"Error code: {status_code} - {message}")
        self.status_code = status_code


def rate_limited(retry_in: str = "2s") -> FakeAPIError:
    return FakeAPIError(429, f"Rate limit reached ... Please try again in {retry_in}.")


class FailingChatModel(GenericFakeChatModel):
    """Chat model that raises `error` before the first token, or after
    `after_tokens` tokens if given (a mid-stream failure)."""

    error: BaseException
    after_tokens: int | None = None
    calls: int = 0

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        object.__setattr__(self, "calls", self.calls + 1)
        if self.after_tokens is None:
            raise self.error
        for i, chunk in enumerate(super()._stream(messages, stop=stop, run_manager=run_manager, **kwargs)):
            if i == self.after_tokens:
                raise self.error
            yield chunk

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.after_tokens is not None:  # GenericFakeChatModel._stream builds its reply via _generate
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        object.__setattr__(self, "calls", self.calls + 1)
        raise self.error


def failing(
    error: BaseException, *, after_tokens: int | None = None, text: str = "partial reply here"
) -> FailingChatModel:
    return FailingChatModel(messages=iter([AIMessage(content=text)]), error=error, after_tokens=after_tokens)
