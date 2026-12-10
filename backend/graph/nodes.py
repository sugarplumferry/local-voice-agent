import asyncio
import base64
import logging
import time

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_ollama import ChatOllama
from langgraph.graph import END
from langgraph.runtime import Runtime

from config import settings
from services.redis_memory import RedisMemory

from .reply_stream import GRAMMAR_MARKER, ReplyStreamer
from .runtime import TurnIO, llm_config, turn_io, wait_user_silent
from .state import AgentState

logger = logging.getLogger(__name__)

# Retry budget for LLM streaming. Voice has tighter latency than chat so we keep
# retries small. Production should make these configurable per-provider.
LLM_MAX_ATTEMPTS = 3
LLM_BACKOFF_BASE_SEC = 0.5


def _classify_llm_error(exc: BaseException) -> str:
    """Return 'transient' | 'rate_limit' | 'hard'.

    Same pattern as OpenClaw's classifyCompactionReason: rather than `try/except`
    blindly retrying, look at the error and pick the right policy.
    """
    msg = str(exc).lower()
    status = getattr(exc, "status_code", None) or getattr(exc, "http_status", None)
    if status == 429 or "rate limit" in msg or "too many requests" in msg:
        return "rate_limit"
    if status and 400 <= int(status) < 500 and status != 429:
        # 4xx (auth, bad request, content-policy) is rarely fixed by retry
        return "hard"
    if isinstance(exc, asyncio.CancelledError):
        return "hard"  # user barge-in / shutdown — do not retry
    if "tool_use_failed" in msg:
        # Groq Llama: model emitted raw text instead of structured tool call.
        # Worth retrying — next sample may parse cleanly.
        return "transient"
    return "transient"  # default: network/5xx/timeout


# Used when the caller passes no TurnIO.memory (LangGraph Studio).
_memory = RedisMemory()

# Built from GRAMMAR_MARKER so the prompt always asks for what ReplyStreamer splits on.
_MARKER = GRAMMAR_MARKER.strip()  # "GRAMMAR:"
SYSTEM_PROMPT = (
    "You are a friendly partner for spoken English practice. The learner talks to you by voice "
    "and your reply is read aloud to them, so talk the way people talk: one to three short sentences.\n\n"
    "Your reply has up to two parts.\n\n"
    "First, what you say back. React to what the learner told you and keep the conversation going, "
    "for example with a comment or a question about their topic, the way a friend would. Use your own "
    "words: the learner knows what they just said, so hearing their sentence again, even with the "
    "grammar fixed, gives them nothing to answer.\n\n"
    "Second, only when their sentence has a clear grammar error, one more line at the very end:\n"
    f'{_MARKER} By the way, you could say: "<their sentence, corrected>"\n'
    "That line is shown on screen and not read aloud, so the correction goes there and nowhere else. "
    "When the sentence is fine, end after the first part. Casual spoken English such as contractions "
    'or short answers ("Yeah, I guess.") is fine.\n\n'
    "You know only this conversation and, if listed at the end, what you remember from earlier ones. "
    "If the learner asks about anything else they told you before, say you don't remember and ask "
    "again. Never guess: a wrong name or a made-up story is worse than asking.\n\n"
    "Three examples:\n\n"
    "Learner: My cousin buyed a guitar last month.\n"
    "Nice! Is your cousin learning to play, or already good at it?\n"
    f'{_MARKER} By the way, you could say: "My cousin bought a guitar last month."\n\n'
    "Learner: I've been really busy this week.\n"
    "That sounds tiring. What's keeping you so busy?\n\n"
    "Learner: He usually go to the gym after work.\n"
    "That takes discipline. Do you ever go with him?\n"
    f'{_MARKER} By the way, you could say: "He usually goes to the gym after work."'
)


def split_grammar_feedback(full: str) -> tuple[str, str | None]:
    """Split a raw LLM reply into (reply, correction-or-None) at GRAMMAR_MARKER.

    Shared by the graph node and the offline eval so both parse identically."""
    if GRAMMAR_MARKER in full:
        idx = full.index(GRAMMAR_MARKER)
        return full[:idx].strip(), full[idx + len(GRAMMAR_MARKER) :].strip()
    return full.strip(), None


# OpenAI-compatible endpoints of the free-tier providers.
OPENAI_COMPATIBLE_BASE_URLS = {
    "cerebras": "https://api.cerebras.ai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "mistral": "https://api.mistral.ai/v1",
}


def _is_reasoning_model(model: str) -> bool:
    return "gpt-oss" in model


def _build_cloud_llm(
    provider: str,
    model: str,
    api_key: str | None,
    *,
    temperature: float,
    num_predict: int | None,
    streaming: bool,
):
    kw: dict = {"model": model, "api_key": api_key, "temperature": temperature, "streaming": streaming}
    reasoning = _is_reasoning_model(model)
    if reasoning:
        # Reasoning model: keep thinking short; voice latency matters more.
        kw["reasoning_effort"] = "low"
    if num_predict:
        # max_tokens also counts reasoning tokens; without headroom a tight cap
        # (e.g. 20 for fact dedup) is spent on thinking and the answer is empty.
        kw["max_tokens"] = num_predict + (512 if reasoning else 0)

    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(**kw)

    from langchain_openai import ChatOpenAI

    if provider in OPENAI_COMPATIBLE_BASE_URLS:
        kw["base_url"] = OPENAI_COMPATIBLE_BASE_URLS[provider]
        kw["max_retries"] = 0  # the fallback chain decides what to do on 429
    if provider == "gemini" and model.startswith("gemini-2.5-flash"):
        kw["reasoning_effort"] = "none"  # 2.5 Flash thinks by default; the extra delay hurts voice
    return ChatOpenAI(**kw)


def _split_keys(raw: str) -> list[str]:
    return [k.strip() for k in raw.split(",") if k.strip()]


def free_chain_candidates(
    *, temperature: float, num_predict: int | None, streaming: bool, chain: str | None = None
) -> list:
    """(name, model) pairs for `chain` (default settings.llm_free_chain), one
    per configured key.

    Entries are "provider" (model from settings.<provider>_model) or
    "provider:model". Free-tier limits are counted per model, so listing a
    second model of the same provider adds its own quota."""
    out = []
    for entry in _split_keys(chain or settings.llm_free_chain):
        provider, _, model = entry.partition(":")
        if provider == "local":
            out.append(
                ("local", _build_local_llm(temperature=temperature, num_predict=num_predict, streaming=streaming))
            )
            continue
        keys = _split_keys(getattr(settings, f"{provider}_api_key", "") or "")
        model = model or getattr(settings, f"{provider}_model", "")
        for i, key in enumerate(keys, 1):
            name = f"{provider}:{model}" + (f"#{i}" if len(keys) > 1 else "")
            llm = _build_cloud_llm(
                provider, model, key, temperature=temperature, num_predict=num_predict, streaming=streaming
            )
            out.append((name, llm))
    return out


def _get_llm(config: RunnableConfig, *, temperature: float, num_predict: int | None = None, streaming: bool = False):
    cfg = config.get("configurable", {})
    provider = cfg.get("llm_provider", "local")

    if provider == "free":
        from .llm_router import FallbackChatModel

        candidates = free_chain_candidates(temperature=temperature, num_predict=num_predict, streaming=streaming)
        if not candidates:
            raise RuntimeError("llm_provider=free but no free-tier API key is set (GROQ/CEREBRAS/GEMINI_API_KEY)")
        return FallbackChatModel(candidates=candidates)

    if provider in ("openai", "groq", *OPENAI_COMPATIBLE_BASE_URLS):
        model = cfg.get("llm_model") or getattr(settings, f"{provider}_model", "gpt-4o-mini")
        api_key = cfg.get(f"{provider}_api_key") or getattr(settings, f"{provider}_api_key", None)
        return _build_cloud_llm(
            provider, model, api_key, temperature=temperature, num_predict=num_predict, streaming=streaming
        )

    return _build_local_llm(temperature=temperature, num_predict=num_predict, streaming=streaming)


def _build_local_llm(*, temperature: float, num_predict: int | None, streaming: bool):
    kw = {
        "model": settings.ollama_model,
        "base_url": settings.ollama_base_url,
        "temperature": temperature,
        "streaming": streaming,
        "keep_alive": -1,  # keep model in VRAM indefinitely between requests
    }
    if num_predict:
        kw["num_predict"] = num_predict
    return ChatOllama(**kw)


def _build_chat_messages(state: AgentState) -> list:
    system_text = SYSTEM_PROMPT
    facts = state.get("user_facts") or []
    if facts:
        system_text += (
            "\n\nWhat you remember about this learner from earlier conversations:\n"
            + "\n".join(f"- {f}" for f in facts)
            + "\nThis is what you know about them: use it, and when they ask whether you remember, "
            "answer from it in your own words."
        )
    msgs = [SystemMessage(content=system_text)]
    for m in state["messages"]:  # pre-filtered by RedisMemory.get_relevant_messages
        if m["role"] == "user":
            msgs.append(HumanMessage(content=m["content"]))
        elif m["role"] == "assistant":
            msgs.append(AIMessage(content=m["content"]))
    msgs.append(HumanMessage(content=state["current_input"]))
    return msgs


# ---------------------------------------------------------------------------
# The nodes. Graph: transcribe → load_context → (llm_response ∥ tts) → save_turn.
# Each node reads its per-turn I/O (audio, services, sentence queue) from
# runtime.context and streams protocol messages with runtime.stream_writer —
# see runtime.py. `runtime` defaults to None so evals can call a node directly.
# ---------------------------------------------------------------------------


async def transcribe_node(state: AgentState, config: RunnableConfig, runtime: Runtime[TurnIO] | None = None) -> dict:
    """Speech → text, streaming each Whisper segment to the client.

    Text-in mode (LangGraph Studio, /chat): current_input is already set and
    there is no audio, so there is nothing to do."""
    turn, write = turn_io(runtime)
    if state.get("current_input") or turn.audio is None:
        return {"current_input": (state.get("current_input") or "").strip()}

    start = time.perf_counter()
    text = ""
    async for segment in turn.stt.transcribe_streaming(turn.audio, language=settings.whisper_language):
        text += segment
        write({"type": "transcript_update", "text": text.strip()})
    elapsed = round(time.perf_counter() - start, 4)
    text = text.strip()
    turn.mark("stt_done")

    if text and turn.session.get("user_speaking"):
        # The user is still mid-sentence: hold the transcript. If they keep
        # talking, the next utterance cancels this turn (barge-in) and the
        # frontend resends the combined audio, so one thought stays one turn.
        logger.info("Holding transcript — user still speaking after transcribe (%ss)", elapsed)
        await wait_user_silent(turn.session, grace_s=0.3)
        logger.info("Resumed (user paused)")
    if text:
        turn.mark("transcript")  # later than stt_done only if the transcript was held
        write({"type": "transcript", "text": text})

    return {"current_input": text, "node_timings": {**state["node_timings"], "transcribe_node": elapsed}}


def after_transcribe(state: AgentState) -> str:
    """Silence or noise (empty transcript) ends the turn without an LLM call."""
    return "load_context_node" if state.get("current_input") else END


async def load_context_node(state: AgentState, config: RunnableConfig, runtime: Runtime[TurnIO] | None = None) -> dict:
    """Recent + keyword-relevant history for this session, and the learner's
    long-term facts."""
    turn = turn_io(runtime)[0]
    memory = turn.memory or _memory
    messages = await memory.get_relevant_messages(state["session_id"], state["current_input"])
    user_facts = await memory.get_user_facts(state.get("user_id") or state["session_id"])
    turn.mark("context_loaded")
    return {"messages": messages, "user_facts": user_facts}


def _show(turn: TurnIO, write, released: tuple[str, list[str]]) -> None:
    visible, sentences = released
    if visible:
        write({"type": "token", "content": visible})
    for sentence in sentences:
        turn.mark("first_sentence")  # TTS can start speaking now
        turn.sentences.put_nowait(sentence)


# Single LLM call: generates the conversational reply and, if a grammar error
# is present, appends a GRAMMAR: correction line. ReplyStreamer keeps the
# correction out of the chat bubble and out of TTS. Wrapped in a
# classify-and-retry loop so transient LLM failures don't kill the turn.
async def llm_response_node(state: AgentState, config: RunnableConfig, runtime: Runtime[TurnIO] | None = None) -> dict:
    start = time.perf_counter()
    turn, write = turn_io(runtime)
    llm = _get_llm(config, temperature=0.7, streaming=True)
    messages = _build_chat_messages(state)
    reply = ReplyStreamer()

    chunks: list[str] = []
    llm_used: str | None = None  # set by FallbackChatModel: which free provider answered
    try:
        for attempt in range(LLM_MAX_ATTEMPTS):
            try:
                async for chunk in llm.astream(messages, config=config):
                    if chunk.content:
                        turn.mark("llm_first_token")
                        chunks.append(chunk.content)
                        _show(turn, write, reply.feed(chunk.content))
                    llm_used = llm_used or getattr(chunk, "response_metadata", {}).get("llm_candidate")
                break
            except BaseException as exc:  # noqa: BLE001 — we classify below
                if isinstance(exc, asyncio.CancelledError):
                    # Barge-in, or the learner went on talking: the turn was replaced. Not a failure.
                    logger.info("LLM stream cancelled (turn replaced)")
                    raise
                kind = _classify_llm_error(exc)
                # Once a token has streamed, the client has shown (and maybe spoken)
                # it; a retry would replay the reply from the start, so fail instead.
                if kind == "hard" or chunks or attempt == LLM_MAX_ATTEMPTS - 1:
                    logger.error(
                        "LLM failure (kind=%s, attempt=%d/%d): %s",
                        kind,
                        attempt + 1,
                        LLM_MAX_ATTEMPTS,
                        exc,
                    )
                    raise
                wait = LLM_BACKOFF_BASE_SEC * (2**attempt)
                logger.warning(
                    "LLM transient (kind=%s, attempt=%d/%d), retry in %.1fs: %s",
                    kind,
                    attempt + 1,
                    LLM_MAX_ATTEMPTS,
                    wait,
                    exc,
                )
                await asyncio.sleep(wait)
        _show(turn, write, reply.finish())
        turn.mark("llm_done")
    finally:
        turn.sentences.put_nowait(None)  # tts_node stops, even if we failed

    response_text, feedback_text = split_grammar_feedback("".join(chunks))

    if feedback_text:
        await _wait_for_learner(turn, "feedback")
        # Small LLMs sometimes repeat a correction from earlier in the history
        # when the current sentence is fine; never show the same one twice in a row.
        if feedback_text != turn.session.get("last_feedback"):
            write({"type": "feedback", "content": feedback_text})
            turn.session["last_feedback"] = feedback_text
        else:
            logger.info("Suppressed duplicate feedback: %r", feedback_text)

    return {
        "response_text": response_text,
        "feedback_text": feedback_text,
        "grammar_error": feedback_text is not None,
        "llm_used": llm_used,
        "node_timings": {
            **state["node_timings"],
            "llm_response_node": round(time.perf_counter() - start, 4),
        },
    }


async def _wait_for_learner(turn: TurnIO, what: str) -> None:
    """Don't answer a learner who is talking again. They paused (the browser sent
    the first half) and went on: the second half comes as a new utterance, which
    cancels this turn and resends the whole sentence, but only if the agent has
    not spoken yet (frontend TurnTracker). The hold after transcribe misses this:
    Whisper is done ~0.1 s after the pause starts, long before they resume."""
    if turn.session.get("user_speaking"):
        logger.info("Holding %s: the learner is talking again", what)
        await wait_user_silent(turn.session, grace_s=0.3)


# Runs in parallel with llm_response_node: speaks each sentence as soon as the
# LLM finishes it, in order. A failed sentence is skipped, not fatal.
async def tts_node(state: AgentState, runtime: Runtime[TurnIO] | None = None) -> dict:
    turn, write = turn_io(runtime)
    if turn.tts is None:
        return {}  # Studio / evals: no speech

    spent, spoken = 0.0, False
    while (sentence := await turn.sentences.get()) is not None:
        try:
            t0 = time.perf_counter()
            audio_bytes = await turn.tts.text_to_speech(sentence)
            spent += time.perf_counter() - t0
            if not spoken:
                await _wait_for_learner(turn, "first audio")
            write({"type": "audio", "content": base64.b64encode(audio_bytes).decode()})
            spoken = True
            turn.mark("first_audio")  # the headline number: learner stops talking → first speech out
        except Exception:
            logger.exception("TTS error for chunk: %r", sentence)
    turn.mark("tts_done")

    return {"node_timings": {**state["node_timings"], "tts_node": round(spent, 4)}}


_background: set[asyncio.Task] = set()  # keeps fire-and-forget tasks from being garbage-collected


async def save_turn_node(state: AgentState, config: RunnableConfig, runtime: Runtime[TurnIO] | None = None) -> dict:
    """Store the turn in the session history, then start long-term fact
    extraction in the background (it must not delay `done`)."""
    turn = turn_io(runtime)[0]
    timeline = {"timeline": dict(turn.timeline)} if turn.timeline else {}
    response_text = state.get("response_text")
    if not response_text:
        return timeline
    memory = turn.memory or _memory
    await memory.add_turn(state["session_id"], state["current_input"], response_text)

    from . import facts  # imported here: facts imports this module

    task = asyncio.create_task(
        facts.extract_and_store_facts(
            state.get("user_id") or state["session_id"],
            state["current_input"],
            response_text,
            llm_config(config),
            memory=memory,
        )
    )
    _background.add(task)
    task.add_done_callback(_background.discard)
    return timeline
