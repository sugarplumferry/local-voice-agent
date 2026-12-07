"""
API endpoint tests — all external calls are mocked so no live services are needed.
"""

import json
from unittest.mock import AsyncMock, PropertyMock

import fakeredis.aioredis as fake_aioredis
import pytest

from services.redis_memory import RedisMemory
from tests.fakes import FakeTTS, ScriptedLLM

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def parse_sse(text: str) -> list[dict]:
    """Parse an SSE response body into a list of {'event': ..., 'data': ...} dicts."""
    text = text.replace("\r\n", "\n")  # sse_starlette emits \r\n; normalise first
    events = []
    for block in text.strip().split("\n\n"):
        ev: dict = {}
        for line in block.split("\n"):
            if line.startswith("event:"):
                ev["event"] = line[6:].strip()
            elif line.startswith("data:"):
                raw = line[5:].strip()
                try:
                    ev["data"] = json.loads(raw)
                except json.JSONDecodeError:
                    ev["data"] = raw
        if ev:
            events.append(ev)
    return events


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------


class TestHealth:
    def _mock_all_healthy(self, mocker, whisper_loaded: bool = True):
        mocker.patch("routers.health.OllamaService.health", new_callable=AsyncMock, return_value=True)
        mocker.patch("routers.health.OllamaService.model_loaded", new_callable=AsyncMock, return_value=True)
        mocker.patch("routers.health.SpeachesService.health", new_callable=AsyncMock, return_value=True)
        mocker.patch("routers.health.RedisMemory.health", new_callable=AsyncMock, return_value=True)
        from services.whisper_stt import WhisperService

        mocker.patch.object(WhisperService, "is_loaded", new_callable=PropertyMock, return_value=whisper_loaded)

    async def test_all_services_ok(self, client, mocker):
        self._mock_all_healthy(mocker)

        r = await client.get("/health")

        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert all(body["services"].values())

    async def test_degraded_when_ollama_model_not_loaded(self, client, mocker):
        mocker.patch("routers.health.OllamaService.health", new_callable=AsyncMock, return_value=True)
        mocker.patch("routers.health.OllamaService.model_loaded", new_callable=AsyncMock, return_value=False)
        mocker.patch("routers.health.SpeachesService.health", new_callable=AsyncMock, return_value=True)
        mocker.patch("routers.health.RedisMemory.health", new_callable=AsyncMock, return_value=True)
        from services.whisper_stt import WhisperService

        mocker.patch.object(WhisperService, "is_loaded", new_callable=PropertyMock, return_value=True)

        r = await client.get("/health")

        assert r.json()["status"] == "degraded"

    async def test_response_has_expected_service_keys(self, client, mocker):
        self._mock_all_healthy(mocker)

        r = await client.get("/health")

        assert set(r.json()["services"].keys()) == {"ollama", "model_loaded", "speaches_tts", "whisper_loaded", "redis"}


# ---------------------------------------------------------------------------
# POST /transcribe
# ---------------------------------------------------------------------------


class TestTranscribe:
    async def test_returns_transcribed_text(self, client, mocker):
        mocker.patch(
            "routers.transcribe.whisper_service.transcribe",
            new_callable=AsyncMock,
            return_value="I went to school yesterday.",
        )

        r = await client.post(
            "/transcribe",
            files={"audio": ("test.wav", b"fake-wav-bytes", "audio/wav")},
        )

        assert r.status_code == 200
        assert r.json()["text"] == "I went to school yesterday."

    async def test_returns_500_on_stt_failure(self, client, mocker):
        mocker.patch(
            "routers.transcribe.whisper_service.transcribe",
            new_callable=AsyncMock,
            side_effect=Exception("Whisper model error"),
        )

        r = await client.post(
            "/transcribe",
            files={"audio": ("test.wav", b"fake-wav-bytes", "audio/wav")},
        )

        assert r.status_code == 500


# ---------------------------------------------------------------------------
# POST /speak
# ---------------------------------------------------------------------------


class TestSpeak:
    async def test_returns_wav_bytes(self, client, mocker):
        mocker.patch(
            "routers.speak._speaches.text_to_speech",
            new_callable=AsyncMock,
            return_value=b"RIFF\x00fake-wav",
        )

        r = await client.post("/speak", json={"text": "Hello world"})

        assert r.status_code == 200
        assert r.headers["content-type"] == "audio/wav"
        assert r.content.startswith(b"RIFF")

    async def test_returns_base64_when_requested(self, client, mocker):
        mocker.patch(
            "routers.speak._speaches.text_to_speech",
            new_callable=AsyncMock,
            return_value=b"audio-bytes",
        )

        r = await client.post("/speak", json={"text": "Hello", "encode_base64": True})

        assert r.status_code == 200
        assert "audio" in r.json()

    async def test_returns_502_on_tts_failure(self, client, mocker):
        mocker.patch(
            "routers.speak._speaches.text_to_speech",
            new_callable=AsyncMock,
            side_effect=Exception("TTS failed"),
        )

        r = await client.post("/speak", json={"text": "Hello"})

        assert r.status_code == 502


# ---------------------------------------------------------------------------
# POST /chat  (SSE streaming)
# ---------------------------------------------------------------------------


class TestChat:
    """/chat runs the real graph in text-in mode; only the LLM, TTS and Redis
    are faked (same rule as test_ws_protocol.py)."""

    CORRECTION = 'By the way, you could say: "I went to school."'

    @pytest.fixture
    def env(self, monkeypatch):
        llm, tts = ScriptedLLM(), FakeTTS()
        memory = RedisMemory()
        memory._redis = fake_aioredis.FakeRedis(decode_responses=True)

        async def no_facts(*args, **kwargs):
            pass

        monkeypatch.setattr("graph.nodes._get_llm", llm)
        monkeypatch.setattr("routers.chat._speaches", tts)
        monkeypatch.setattr("routers.chat._memory", memory)
        monkeypatch.setattr("graph.facts.extract_and_store_facts", no_facts)
        return llm, tts, memory

    async def chat(self, client, text: str, session_id: str = "t1") -> list[dict]:
        r = await client.post("/chat", json={"text": text, "session_id": session_id})
        assert r.status_code == 200
        return parse_sse(r.text)

    @staticmethod
    def of(events: list[dict], kind: str) -> list[dict]:
        return [e for e in events if e.get("event") == kind]

    async def test_streams_llm_tokens(self, client, env):
        llm, _, _ = env
        llm.queue("Hello there! How are you?")

        events = await self.chat(client, "Hi!")

        assert "".join(e["data"]["content"] for e in self.of(events, "token")) == "Hello there! How are you?"
        assert events[-1]["event"] == "done"

    async def test_feedback_event_emitted_on_grammar_error(self, client, env):
        llm, _, _ = env
        llm.queue(f"That's fine!\nGRAMMAR: {self.CORRECTION}")

        events = await self.chat(client, "I goes to school.")

        assert [e["data"]["content"] for e in self.of(events, "feedback")] == [self.CORRECTION]
        assert "GRAMMAR" not in "".join(e["data"]["content"] for e in self.of(events, "token"))

    async def test_no_feedback_event_for_correct_sentence(self, client, env):
        llm, _, _ = env
        llm.queue("Good job!")

        events = await self.chat(client, "I went to school.")

        assert self.of(events, "feedback") == []

    async def test_one_audio_event_per_sentence(self, client, env):
        llm, tts, _ = env
        llm.queue("Hi! Nice to meet you.")

        events = await self.chat(client, "Hello")

        assert tts.spoken == ["Hi!", "Nice to meet you."]
        assert len(self.of(events, "audio")) == 2

    async def test_done_event_contains_node_timings(self, client, env):
        llm, _, _ = env
        llm.queue("Hello!")

        done = self.of(await self.chat(client, "Hi"), "done")

        assert len(done) == 1
        assert {"llm_response_node", "tts_node"} <= set(done[0]["data"]["node_timings"])

    async def test_turn_saved_to_redis_memory(self, client, env):
        llm, _, memory = env
        llm.queue("Great!")

        await self.chat(client, "Practice sentence.", session_id="t5")

        assert [m["content"] for m in await memory.get_messages("t5")] == ["Practice sentence.", "Great!"]

    async def test_llm_failure_ends_with_an_error_event(self, client, env):
        # No reply queued → the fake LLM raises.
        events = await self.chat(client, "Hello")

        assert events[-1]["event"] == "error"
        assert self.of(events, "done") == []
