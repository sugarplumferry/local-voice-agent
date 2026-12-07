"""
WebSocket endpoint — single persistent connection per client.

Protocol (all JSON except the binary WAV frames):

  Client → Server
    text  {type: "init_session", session_id: str, user_id: str, settings: {...}}
    text  {type: "voice_state",  active: bool}   — frontend VAD: is the user talking
    bytes  <raw WAV audio for one utterance>

  Server → Client (all but stop_playback/done/error are written by graph nodes
  with LangGraph's stream writer — see graph/pipeline.py)
    {type: "transcript_update", text: str}   — progressive segment
    {type: "transcript",        text: str}   — final confirmed transcript
    {type: "token",             content: str}
    {type: "feedback",          content: str}
    {type: "audio",             content: str}  — base64 WAV (one per sentence)
    {type: "stop_playback"}                    — barge-in: drop queued / playing audio
    {type: "done",              node_timings: dict, timeline: dict}  — timeline: seconds
                                               since the audio arrived (first_audio, ...)
    {type: "error",             message: str}
"""

import asyncio
import json
import logging
import time

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from graph.pipeline import pipeline
from graph.runtime import TurnIO
from graph.state import new_turn_state
from services.redis_memory import RedisMemory
from services.speaches import SpeachesService
from services.whisper_stt import whisper_service

logger = logging.getLogger(__name__)
router = APIRouter()
_memory = RedisMemory()
_speaches = SpeachesService()


def _build_providers(user_settings: dict) -> dict:
    """Return {stt_service, tts_service, pipeline_config} based on user settings."""
    api_key = (user_settings.get("openai_api_key") or "").strip()
    groq_key = (user_settings.get("groq_api_key") or "").strip()

    # STT
    if user_settings.get("stt") == "openai" and api_key:
        from services.openai_stt import OpenAISTTService

        stt_service = OpenAISTTService(api_key)
    else:
        stt_service = whisper_service

    # TTS
    if user_settings.get("tts") == "openai" and api_key:
        from services.openai_tts import OpenAITTSService

        tts_service = OpenAITTSService(api_key, voice=user_settings.get("tts_voice", "alloy"))
    else:
        tts_service = _speaches

    # LLM — passed via LangGraph configurable
    pipeline_config: dict = {"metadata": {}}
    llm_choice = user_settings.get("llm", "local")
    if llm_choice == "openai" and api_key:
        pipeline_config["configurable"] = {
            "llm_provider": "openai",
            "openai_api_key": api_key,
            "llm_model": user_settings.get("llm_model", "gpt-4o-mini"),
        }
    elif llm_choice == "free":
        # Server-side chain of free-tier providers; keys come from .env, not the browser.
        pipeline_config["configurable"] = {"llm_provider": "free"}
    elif llm_choice == "groq" and groq_key:
        pipeline_config["configurable"] = {
            "llm_provider": "groq",
            "groq_api_key": groq_key,
            "llm_model": user_settings.get("groq_model", "openai/gpt-oss-20b"),
        }

    return {"stt": stt_service, "tts": tts_service, "pipeline_config": pipeline_config}


@router.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    session_id = "default"
    user_id = "default"  # long-term identity (fact scope) — distinct from session
    current_task: asyncio.Task | None = None
    providers = _build_providers({})  # default: all local
    # Per-connection cross-turn state.
    #   last_feedback — suppress the small-LLM tic of regurgitating a grammar
    #     correction from earlier history when the current turn has no error.
    #   user_speaking — frontend-reported VAD state; used to hold transcript
    #     finalization while the user is still mid-sentence after transcribe.
    session_state: dict = {"last_feedback": None, "user_speaking": False}
    logger.info("WebSocket connected")

    try:
        while True:
            msg = await ws.receive()

            # Raw ws.receive() does NOT raise WebSocketDisconnect — it returns a
            # {"type": "websocket.disconnect"} message. Detect it and break, or
            # the next receive() raises RuntimeError ("Cannot call receive once
            # a disconnect message has been received").
            if msg.get("type") == "websocket.disconnect":
                raise WebSocketDisconnect(msg.get("code", 1000))

            if msg.get("text"):
                try:
                    data = json.loads(msg["text"])
                except json.JSONDecodeError:
                    continue
                if data.get("type") == "voice_state":
                    session_state["user_speaking"] = bool(data.get("active"))
                    continue
                if data.get("type") == "init_session":
                    session_id = data.get("session_id", "default")
                    # Fall back to session_id when the client did not send a
                    # persistent user_id (older frontends). This preserves
                    # backwards compatibility but disables long-term memory.
                    user_id = data.get("user_id") or session_id
                    providers = _build_providers(data.get("settings", {}))
                    logger.info(
                        "Session init: session=%s user=%s  stt=%s tts=%s llm=%s",
                        session_id,
                        user_id,
                        type(providers["stt"]).__name__,
                        type(providers["tts"]).__name__,
                        providers["pipeline_config"].get("configurable", {}).get("llm_provider", "local"),
                    )

            elif msg.get("bytes"):
                received_at = time.perf_counter()  # the learner just stopped talking: the timeline starts here
                # Barge-in: a new utterance arrived while the previous one is
                # still being processed. Cancel everything cleanly:
                #  1. tell the client to stop any audio currently playing
                #  2. cancel the in-flight task (aborts LLM stream + drains TTS queue)
                #  3. wait for it to fully unwind before starting the new task
                if current_task and not current_task.done():
                    await _send(ws, {"type": "stop_playback"})
                    current_task.cancel()
                    try:
                        await current_task
                    except asyncio.CancelledError:
                        pass
                    except Exception:
                        logger.exception("Previous task raised during barge-in cancel")

                current_task = asyncio.create_task(
                    _handle_utterance(ws, msg["bytes"], session_id, user_id, providers, session_state, received_at)
                )

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected (session=%s)", session_id)
        if current_task and not current_task.done():
            current_task.cancel()


async def _send(ws: WebSocket, payload: dict) -> None:
    """Send JSON, silently dropping if the socket is already closed."""
    try:
        await ws.send_json(payload)
    except Exception:
        pass


async def _handle_utterance(
    ws: WebSocket,
    wav_bytes: bytes,
    session_id: str,
    user_id: str,
    providers: dict,
    session_state: dict,
    received_at: float | None = None,
) -> None:
    """Run one voice turn through the graph. The nodes stream every protocol
    message themselves (stream_mode="custom"); this forwards them as-is and
    adds only `error` and `done`.

    Barge-in cancels the task running this coroutine; LangGraph then cancels
    the running nodes, and CancelledError propagates to the websocket loop."""
    pipeline_config = providers["pipeline_config"]
    turn = TurnIO(
        audio=wav_bytes,
        stt=providers["stt"],
        tts=providers["tts"],
        memory=_memory,
        session=session_state,
        started_at=received_at or time.perf_counter(),
    )
    config = {
        **pipeline_config,
        "run_name": "voice_turn",
        "metadata": {**pipeline_config.get("metadata", {}), "session_id": session_id, "user_id": user_id},
    }

    final: dict = {}
    try:
        async for mode, chunk in pipeline.astream(
            new_turn_state(session_id, user_id), config=config, context=turn, stream_mode=["custom", "values"]
        ):
            if mode == "custom":
                await _send(ws, chunk)
            else:
                final = chunk
    except Exception as exc:
        logger.exception("Voice turn failed")
        await _send(ws, {"type": "error", "message": str(exc)})
        return

    await _send(
        ws, {"type": "done", "node_timings": final.get("node_timings", {}), "timeline": final.get("timeline", {})}
    )
