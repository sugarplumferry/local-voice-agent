"""
Integration tests for the /ws voice protocol.

The real FastAPI app, the real WebSocket handler and the real LangGraph pipeline
run here. Only the outside world is faked: STT, TTS, the LLM and Redis.

These tests describe the protocol from the browser's point of view (messages in,
messages out), so they should keep passing if the orchestration moves from
ws.py into LangGraph. If one fails after such a refactor, behaviour changed.
"""

import time

import fakeredis.aioredis as fake_aioredis
import pytest
from starlette.testclient import TestClient

import routers.ws as ws_module
from main import app
from tests.fakes import FakeSTT, FakeTTS, ScriptedLLM

# The handler polls / sleeps in a few places; guard against a hung socket.
pytestmark = pytest.mark.timeout(15)


class Env:
    def __init__(self, stt: FakeSTT, tts: FakeTTS, llm: ScriptedLLM, extract_calls: list) -> None:
        self.stt, self.tts, self.llm, self.extract_calls = stt, tts, llm, extract_calls


@pytest.fixture
def env(monkeypatch) -> Env:
    stt, tts, llm = FakeSTT(), FakeTTS(), ScriptedLLM()
    extract_calls: list = []

    async def fake_extract(*args, **kwargs):
        extract_calls.append(args)

    monkeypatch.setattr(ws_module, "whisper_service", stt)
    monkeypatch.setattr(ws_module, "_speaches", tts)
    monkeypatch.setattr("graph.nodes._get_llm", llm)
    monkeypatch.setattr(ws_module._memory, "_redis", fake_aioredis.FakeRedis(decode_responses=True))
    monkeypatch.setattr("graph.facts.extract_and_store_facts", fake_extract)
    return Env(stt, tts, llm, extract_calls)


@pytest.fixture
def socket(env):
    # No `with TestClient(...)`: that would run the app lifespan and load Whisper.
    client = TestClient(app)
    with client.websocket_connect("/ws") as s:
        s.send_json({"type": "init_session", "session_id": "sess-1", "user_id": "user-1", "settings": {}})
        yield s


def speak(socket, text: str) -> list[dict]:
    """Send one utterance and collect server messages until the turn ends."""
    socket.send_bytes(text.encode())
    return collect(socket)


def collect(socket) -> list[dict]:
    msgs = []
    while True:
        msg = socket.receive_json()
        msgs.append(msg)
        if msg["type"] in ("done", "error"):
            return msgs


def of_type(msgs: list[dict], kind: str) -> list[dict]:
    return [m for m in msgs if m["type"] == kind]


def streamed_text(msgs: list[dict]) -> str:
    return "".join(m["content"] for m in of_type(msgs, "token"))


# ─── Happy path ──────────────────────────────────────────────────────────────


class TestTurn:
    def test_message_order(self, socket, env):
        env.llm.queue("That sounds fun. What did you learn?")

        msgs = speak(socket, "I went to school.")
        types = [m["type"] for m in msgs]

        assert types[0] == "transcript_update"
        assert types.index("transcript") < types.index("token")
        assert types[-1] == "done"
        assert "error" not in types

    def test_transcript_is_built_from_segments(self, socket, env):
        env.llm.queue("Nice.")

        msgs = speak(socket, "I went|to school|yesterday.")

        assert [m["text"] for m in of_type(msgs, "transcript_update")] == [
            "I went",
            "I went to school",
            "I went to school yesterday.",
        ]
        assert of_type(msgs, "transcript")[0]["text"] == "I went to school yesterday."

    def test_tokens_reassemble_the_full_reply(self, socket, env):
        reply = "That sounds fun. What did you learn?"
        env.llm.queue(reply)

        msgs = speak(socket, "I went to school.")

        assert streamed_text(msgs) == reply

    def test_one_audio_message_per_sentence_in_order(self, socket, env):
        env.llm.queue("That sounds fun. What did you learn? Tell me more")

        msgs = speak(socket, "I went to school.")

        assert env.tts.spoken == ["That sounds fun.", "What did you learn?", "Tell me more"]
        assert len(of_type(msgs, "audio")) == 3

    def test_done_reports_timings(self, socket, env):
        env.llm.queue("Great.")

        done = speak(socket, "Hello there.")[-1]

        assert {"transcribe_node", "llm_response_node", "tts_node"} <= set(done["node_timings"])

    def test_done_reports_the_timeline_in_order(self, socket, env):
        env.llm.queue("Great. Tell me more.")

        timeline = speak(socket, "Hello there.")[-1]["timeline"]

        order = ["stt_done", "transcript", "context_loaded", "llm_first_token", "first_sentence", "first_audio"]
        assert [timeline[m] for m in order] == sorted(timeline[m] for m in order)
        assert timeline["first_audio"] <= timeline["tts_done"]

    def test_first_audio_waits_for_speech_not_text(self, socket, env):
        # The headline latency is "learner stops talking → first audio", so a
        # slow TTS must show up in it even though the text was ready long before.
        env.llm.queue("Slow one <slow-tts>. Fast one.")

        timeline = speak(socket, "Hello there.")[-1]["timeline"]

        assert timeline["first_sentence"] < 1
        assert timeline["first_audio"] >= 2

    def test_first_sentence_is_spoken_while_the_model_is_still_writing(self, socket, env):
        # The point of sentence-level TTS: the learner hears the first sentence
        # without waiting for the whole reply.
        env.llm.queue("Nice one. <pause>What else did you do?")

        msgs = speak(socket, "Hello there.")
        types = [m["type"] for m in msgs]
        first_audio = types.index("audio")
        last_token = max(i for i, t in enumerate(types) if t == "token")
        timeline = msgs[-1]["timeline"]

        assert streamed_text(msgs) == "Nice one. What else did you do?"
        assert first_audio < last_token, f"first audio came after the whole reply: {types}"
        assert timeline["first_audio"] < timeline["llm_done"]

    def test_learner_message_is_sent_to_llm(self, socket, env):
        env.llm.queue("Great.")

        speak(socket, "I like jazz music.")

        assert env.llm.prompts[-1][-1].content == "I like jazz music."


# ─── Grammar correction ──────────────────────────────────────────────────────


class TestGrammarFeedback:
    CORRECTION = 'By the way, you could say: "I went to school yesterday."'

    def test_correction_is_sent_as_feedback_not_as_reply(self, socket, env):
        env.llm.queue(f"Nice! What did you study?\nGRAMMAR: {self.CORRECTION}")

        msgs = speak(socket, "I goes to school yesterday.")

        assert streamed_text(msgs) == "Nice! What did you study?"
        assert [m["content"] for m in of_type(msgs, "feedback")] == [self.CORRECTION]

    def test_correction_is_never_spoken(self, socket, env):
        env.llm.queue(f"Nice! What did you study?\nGRAMMAR: {self.CORRECTION}")

        speak(socket, "I goes to school yesterday.")

        assert env.tts.spoken == ["Nice!", "What did you study?"]
        assert not any("GRAMMAR" in s or "you could say" in s for s in env.tts.spoken)

    def test_reply_without_trailing_punctuation_before_marker_is_still_spoken(self, socket, env):
        env.llm.queue(f"Nice one\nGRAMMAR: {self.CORRECTION}")

        msgs = speak(socket, "I goes to school yesterday.")

        assert streamed_text(msgs) == "Nice one"
        assert env.tts.spoken == ["Nice one"]

    def test_correct_sentence_gets_no_feedback(self, socket, env):
        env.llm.queue("Nice! What did you study?")

        msgs = speak(socket, "I went to school yesterday.")

        assert of_type(msgs, "feedback") == []

    def test_repeated_identical_correction_is_suppressed(self, socket, env):
        env.llm.queue(f"Okay.\nGRAMMAR: {self.CORRECTION}", f"Sure.\nGRAMMAR: {self.CORRECTION}")

        first = speak(socket, "I goes to school yesterday.")
        second = speak(socket, "Yes I goes.")

        assert len(of_type(first, "feedback")) == 1
        assert of_type(second, "feedback") == []


# ─── Memory ──────────────────────────────────────────────────────────────────


class TestMemory:
    def test_previous_turn_is_included_in_next_prompt(self, socket, env):
        env.llm.queue("Nice to meet you, Charlie.", "You told me already!")

        speak(socket, "My name is Charlie.")
        speak(socket, "What is my name?")

        history = [m.content for m in env.llm.prompts[-1][1:-1]]  # skip system + current input
        assert history == ["My name is Charlie.", "Nice to meet you, Charlie."]

    def test_fact_extraction_is_started_after_the_turn(self, socket, env):
        env.llm.queue("Nice to meet you, Charlie.")

        speak(socket, "My name is Charlie.")
        # It is a fire-and-forget background task, so it may start just after "done".
        deadline = time.monotonic() + 2
        while not env.extract_calls and time.monotonic() < deadline:
            time.sleep(0.01)

        assert len(env.extract_calls) == 1
        user_id, user_text, reply, _cfg = env.extract_calls[0]
        assert (user_id, user_text, reply) == ("user-1", "My name is Charlie.", "Nice to meet you, Charlie.")


# ─── Edge cases and failures ─────────────────────────────────────────────────


class TestFailures:
    def test_silence_ends_turn_without_calling_llm(self, socket, env):
        msgs = speak(socket, "<silence>")

        assert [m["type"] for m in msgs] == ["done"]
        assert env.llm.calls == []

    def test_stt_error_is_reported(self, socket, env):
        msgs = speak(socket, "<error>")

        assert msgs[-1]["type"] == "error"
        assert "whisper exploded" in msgs[-1]["message"]

    def test_llm_error_is_reported(self, socket, env):
        # No reply queued → the fake LLM raises.
        msgs = speak(socket, "Hello there.")

        assert msgs[-1]["type"] == "error"

    def test_mid_stream_llm_failure_is_not_retried(self, socket, env, monkeypatch):
        # Part of the reply was already shown and queued for speech; a retry
        # would replay it from the start, so the learner would get it twice.
        from tests.fakes import FakeAPIError, failing

        model = failing(FakeAPIError(500), after_tokens=3, text="I think that is great.")
        monkeypatch.setattr("graph.nodes._get_llm", lambda config, **kw: model)

        msgs = speak(socket, "Hello there.")

        assert model.calls == 1
        assert msgs[-1]["type"] == "error"
        assert streamed_text(msgs).count("I think") <= 1

    def test_one_failed_tts_sentence_does_not_break_the_turn(self, socket, env):
        env.llm.queue("First sentence. Broken <tts-fail> one. Last sentence.")

        msgs = speak(socket, "Hello there.")

        assert msgs[-1]["type"] == "done"
        assert env.tts.spoken == ["First sentence.", "Last sentence."]

    def test_connection_survives_an_error(self, socket, env):
        speak(socket, "<error>")
        env.llm.queue("Still here.")

        msgs = speak(socket, "Hello again.")

        assert msgs[-1]["type"] == "done"

    def test_invalid_json_text_frame_is_ignored(self, socket, env):
        socket.send_text("{not json")
        env.llm.queue("Fine.")

        assert speak(socket, "Hello.")[-1]["type"] == "done"


# ─── Barge-in ────────────────────────────────────────────────────────────────


class TestBargeIn:
    def test_new_utterance_cancels_the_running_turn(self, socket, env):
        env.llm.queue("Answer to the second one.")

        socket.send_bytes(b"slow:first thought")  # still transcribing...
        msgs = speak(socket, "second thought")  # ...when the user speaks again

        assert msgs[0]["type"] == "stop_playback"
        assert env.stt.cancelled == [b"slow:first thought"]
        assert [m["text"] for m in of_type(msgs, "transcript")] == ["second thought"]
        assert len(of_type(msgs, "done")) == 1
        assert len(env.llm.calls) == 1  # the cancelled turn never reached the LLM

    def test_new_utterance_while_reply_is_being_spoken(self, socket, env):
        # Cancel lands in the LLM/TTS phase, not in STT: the pending sentences
        # of the old reply must be dropped, not spoken after the new one.
        env.llm.queue("Old one <slow-tts>. Old two. Old three.", "New reply.")

        socket.send_bytes(b"first thought")
        while socket.receive_json()["type"] != "token":
            pass  # first turn reached the LLM...
        time.sleep(0.3)  # ...the fake LLM has finished; sentence 1 is in slow TTS, 2-3 are queued
        msgs = speak(socket, "second thought")

        assert "stop_playback" in [m["type"] for m in msgs]
        assert env.tts.cancelled == ["Old one <slow-tts>."]
        assert env.tts.spoken == ["New reply."]  # "Old two/three" were drained, never spoken
        assert len(of_type(msgs, "done")) == 1


class TestUserStillSpeaking:
    def test_transcript_is_held_until_the_user_pauses(self, socket, env):
        # Whisper can finish before the user has finished the thought. While the
        # browser reports voice_state.active, the turn must not go to the LLM.
        env.llm.queue("Got it.")
        socket.send_json({"type": "voice_state", "active": True})

        socket.send_bytes(b"I was thinking")
        assert socket.receive_json()["type"] == "transcript_update"
        time.sleep(0.5)
        assert env.llm.calls == []  # held

        socket.send_json({"type": "voice_state", "active": False})
        msgs = collect(socket)

        assert of_type(msgs, "transcript")[0]["text"] == "I was thinking"
        assert len(env.llm.calls) == 1


class TestFreeFallbackChain:
    """The "Free (auto)" provider through the real /ws handler: the first
    provider is rate-limited, the second answers."""

    @pytest.fixture
    def chain_llm(self, monkeypatch, env):
        from graph.llm_router import FallbackChatModel
        from tests.fakes import failing, rate_limited

        def build(config, **kw):
            return FallbackChatModel(
                candidates=[("down", failing(rate_limited())), ("up", env.llm(config, **kw))], cooldowns={}
            )

        monkeypatch.setattr("graph.nodes._get_llm", build)

    def test_reply_streams_once_from_the_fallback(self, socket, env, chain_llm):
        # The inner model's own stream events must not be forwarded as well,
        # or every token would reach the browser twice.
        reply = "That sounds fun. What did you learn?"
        env.llm.queue(reply)

        msgs = speak(socket, "I went to school.")

        assert streamed_text(msgs) == reply
        assert env.tts.spoken == ["That sounds fun.", "What did you learn?"]
