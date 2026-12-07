"""
Unit tests for services/whisper_stt.py (the real faster-whisper model is replaced
by a fake with the same lazy-generator behaviour).

What these protect:
  - The hallucination filter drops Whisper's typical junk ("Thank you.", "you")
    but keeps real short answers.
  - Regression for the "stuck on transcribing" bug: a cancelled transcription
    must stop using the single worker thread, or every later utterance waits
    behind a growing backlog.
"""

import asyncio
import time
import types

import pytest

from services.whisper_stt import WhisperService, _looks_like_whisper_garbage


class TestHallucinationFilter:
    @pytest.mark.parametrize(
        "text",
        ["Thank you.", "thank you", "Thanks for watching!", "you", "...", "", "a", "Bye bye."],
    )
    def test_common_hallucinations_are_dropped(self, text):
        assert _looks_like_whisper_garbage(text, avg_logprob=-0.2, no_speech_prob=0.1)

    @pytest.mark.parametrize(
        "text", ["Yes.", "No, I don't.", "I went to school yesterday.", "Thank you so much for that"]
    )
    def test_real_speech_is_kept(self, text):
        assert not _looks_like_whisper_garbage(text, avg_logprob=-0.3, no_speech_prob=0.1)

    @pytest.mark.parametrize(
        "text",
        [
            "Thank you for watching. I'll see you guys in the next video. Bye.",  # seen in a real trace
            "Thank you for watching!",
            "Please like and subscribe. Thanks.",
        ],
    )
    def test_youtube_outros_are_dropped_even_several_in_one_segment(self, text):
        assert _looks_like_whisper_garbage(text, avg_logprob=-0.2, no_speech_prob=0.1)

    @pytest.mark.parametrize("text", ["Bye.", "Okay.", "I'll see you tomorrow. Bye.", "Thank you. I went home."])
    def test_a_real_sentence_next_to_a_stock_phrase_is_kept(self, text):
        assert not _looks_like_whisper_garbage(text, avg_logprob=-0.3, no_speech_prob=0.1)

    def test_low_confidence_is_dropped(self):
        assert _looks_like_whisper_garbage("I went home", avg_logprob=-1.5, no_speech_prob=0.1)

    def test_probable_silence_is_dropped(self):
        assert _looks_like_whisper_garbage("I went home", avg_logprob=-0.2, no_speech_prob=0.9)


class _SlowFakeModel:
    """Mimics faster-whisper: transcribe() returns a LAZY generator, and each
    segment takes time to decode. Counts how many segments were decoded."""

    def __init__(self, n_segments: int = 20, seconds_per_segment: float = 0.05) -> None:
        self.n = n_segments
        self.dt = seconds_per_segment
        self.decoded = 0

    def transcribe(self, *args, **kwargs):
        def segments():
            for i in range(self.n):
                time.sleep(self.dt)
                self.decoded += 1
                yield types.SimpleNamespace(text=f" word{i}", avg_logprob=-0.1, no_speech_prob=0.0)

        return segments(), None


@pytest.fixture
def service() -> WhisperService:
    svc = WhisperService()
    svc._model = _SlowFakeModel()
    return svc


async def _consume(svc: WhisperService) -> list[str]:
    return [seg async for seg in svc.transcribe_streaming(b"", language="en")]


class TestStreaming:
    async def test_yields_all_segments(self, service):
        segments = await _consume(service)

        assert segments == [f" word{i}" for i in range(20)]

    async def test_cancelled_job_stops_decoding(self, service):
        model = service._model
        task = asyncio.create_task(_consume(service))
        await asyncio.sleep(0.2)  # let a few segments decode

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.2)  # give the worker time to notice the flag

        # Before the fix all 20 segments were decoded even though nobody listened.
        assert model.decoded < model.n

    async def test_next_job_is_not_blocked_by_cancelled_one(self, service):
        task = asyncio.create_task(_consume(service))
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        start = time.perf_counter()
        segments = await _consume(service)
        elapsed = time.perf_counter() - start

        assert len(segments) == 20
        # 20 segments x 0.05 s = 1.0 s of real work. If the cancelled job had kept
        # the single worker busy, this would take noticeably longer.
        assert elapsed < 1.6
