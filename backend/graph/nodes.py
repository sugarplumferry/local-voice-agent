import asyncio
import logging
import time

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_ollama import ChatOllama

from config import settings
from services.speaches import SpeachesService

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


_speaches = SpeachesService()

# Marker the LLM appends when it detects a grammar error.
# Must match the detection string used in ws.py.
GRAMMAR_MARKER = "\nGRAMMAR:"

SYSTEM_PROMPT = (
    "You are a friendly English speaking practice partner. "
    "Respond naturally and keep sentences short and conversational.\n\n"
    "If the user's message contains a clear grammar error, append a correction "
    "at the very end of your reply on a new line formatted EXACTLY as:\n"
    'GRAMMAR: By the way, you could say: "<corrected version>"\n'
    "If there are no grammar errors, do not include a GRAMMAR line."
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


def free_chain_candidates(*, temperature: float, num_predict: int | None, streaming: bool) -> list:
    """(name, model) pairs for settings.llm_free_chain, one per configured key.

    Entries are "provider" (model from settings.<provider>_model) or
    "provider:model". Free-tier limits are counted per model, so listing a
    second model of the same provider adds its own quota."""
    out = []
    for entry in _split_keys(settings.llm_free_chain):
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
            "\n\nWhat I remember about this learner across sessions:\n"
            + "\n".join(f"- {f}" for f in facts)
            + "\nUse these facts to personalize tone and difficulty, "
            "but do not quote them back verbatim."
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
# Node 1 – transcribe_node
# ---------------------------------------------------------------------------
async def transcribe_node(state: AgentState) -> dict:
    if "transcribe_node" in state["node_timings"]:
        return {}
    start = time.perf_counter()
    return {
        "node_timings": {
            **state["node_timings"],
            "transcribe_node": round(time.perf_counter() - start, 4),
        }
    }


# ---------------------------------------------------------------------------
# Node 2 – llm_response_node
# Single LLM call: generates the conversational reply and, if a grammar error
# is present, appends a GRAMMAR: correction line that ws.py strips before TTS.
# Wrapped in a classify-and-retry loop so transient LLM failures don't kill
# the whole utterance.
# ---------------------------------------------------------------------------
async def llm_response_node(state: AgentState, config: RunnableConfig) -> dict:
    start = time.perf_counter()
    llm = _get_llm(config, temperature=0.7, streaming=True)
    messages = _build_chat_messages(state)

    chunks: list[str] = []
    llm_used: str | None = None  # set by FallbackChatModel: which free provider answered
    last_err: BaseException | None = None
    for attempt in range(LLM_MAX_ATTEMPTS):
        chunks = []  # restart accumulator on each attempt
        try:
            async for chunk in llm.astream(messages, config=config):
                if chunk.content:
                    chunks.append(chunk.content)
                llm_used = llm_used or getattr(chunk, "response_metadata", {}).get("llm_candidate")
            last_err = None
            break
        except BaseException as exc:  # noqa: BLE001 — we classify below
            last_err = exc
            kind = _classify_llm_error(exc)
            if kind == "hard" or attempt == LLM_MAX_ATTEMPTS - 1:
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

    if last_err is not None and not chunks:
        raise last_err

    response_text, feedback_text = split_grammar_feedback("".join(chunks))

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


# ---------------------------------------------------------------------------
# Node 3 – tts_node
# No-op when skip_tts=True (ws.py handles TTS per-sentence externally).
# ---------------------------------------------------------------------------
async def tts_node(state: AgentState) -> dict:
    if state.get("skip_tts"):
        return {"audio_output": None}

    start = time.perf_counter()
    audio_b64: str | None = None
    try:
        audio_bytes = await _speaches.text_to_speech(state.get("response_text") or "")
        import base64

        audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")
    except Exception:
        pass
    return {
        "audio_output": audio_b64,
        "node_timings": {
            **state["node_timings"],
            "tts_node": round(time.perf_counter() - start, 4),
        },
    }
