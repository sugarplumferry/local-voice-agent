"""
Free-tier LLM fallback chain.

Free API tiers have small per-minute / per-day limits, so instead of retrying the
provider that just said 429, move on to the next one and leave the limited one
alone until its quota window has passed:

    groq (key 1) -> groq (key 2) -> cerebras -> gemini -> ...

FallbackChatModel is an ordinary LangChain chat model, so every caller
(llm_response_node, fact extraction in ws.py, the eval) uses it unchanged.

Rules:
- A candidate is skipped only for failures *before the first token*. Once text
  has streamed to the user, a mid-stream error is raised (the node's retry loop
  restarts the whole reply).
- 429 -> cooldown for the time the provider asks for ("try again in 2s",
  retry-after header, Gemini retryDelay), default 30s.
- 401/402/403/404 -> long cooldown (bad key, no billing/free plan enabled, model
  retired; retrying won't fix any of these).
- Other errors (5xx, timeout) -> try the next one, no cooldown.
- If every candidate is cooling down, they are still tried, soonest-to-recover
  first; a cooldown is an estimate, and failing without trying helps nobody.
- CancelledError (barge-in) is never swallowed.

Each attempt runs as a child run with metadata FALLBACK_ATTEMPT_KEY, so LangSmith
shows which provider failed and which answered. ws.py ignores stream events that
carry that key (a tag would not survive astream_events); the outer model
re-emits the winning tokens.
"""

import asyncio
import logging
import re
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

from langchain_core.callbacks import AsyncCallbackManager, AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import ConfigDict, Field

logger = logging.getLogger(__name__)

# Run-metadata key set on every attempt (value = candidate name).
FALLBACK_ATTEMPT_KEY = "llm_candidate"
DEFAULT_RATE_LIMIT_COOLDOWN_S = 30.0
AUTH_COOLDOWN_S = 600.0
PERMANENT_ERROR_STATUSES = (401, 402, 403, 404)
MAX_COOLDOWN_S = 3600.0

# name -> monotonic time until which the candidate should be avoided.
# Module-level so the knowledge survives across requests and connections.
COOLDOWNS: dict[str, float] = {}

_TRY_AGAIN = re.compile(r"try again in (?:(\d+)h)?(?:(\d+)m(?!s))?(?:(\d+(?:\.\d+)?)(ms|s))?", re.I)
_RETRY_DELAY = re.compile(r"retry_?delay\W+(\d+(?:\.\d+)?)s", re.I)


def _status(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None) or getattr(exc, "http_status", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    try:
        return int(status) if status is not None else None
    except (TypeError, ValueError):
        return None


def is_rate_limit(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return _status(exc) == 429 or "rate limit" in msg or "too many requests" in msg or "resource_exhausted" in msg


def retry_after_seconds(exc: BaseException) -> float | None:
    """How long the provider asked us to wait, if it said so."""
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers is not None:
        try:
            value = headers.get("retry-after")
            if value is not None:
                return float(value)
        except (TypeError, ValueError):
            pass
    msg = str(exc)
    m = _TRY_AGAIN.search(msg)
    if m and any(m.groups()):
        h, mins, num, unit = m.groups()
        secs = int(h or 0) * 3600 + int(mins or 0) * 60
        if num:
            secs += float(num) / (1000 if unit == "ms" else 1)
        return secs
    m = _RETRY_DELAY.search(msg)
    if m:
        return float(m.group(1))
    return None


def cooldown_for(exc: BaseException) -> float | None:
    """Seconds to avoid a candidate after this failure (None = no cooldown)."""
    if is_rate_limit(exc):
        wait = retry_after_seconds(exc)
        return min(max(wait if wait is not None else DEFAULT_RATE_LIMIT_COOLDOWN_S, 1.0), MAX_COOLDOWN_S)
    if _status(exc) in PERMANENT_ERROR_STATUSES:
        return AUTH_COOLDOWN_S
    return None


class AllProvidersFailed(Exception):
    """Every candidate failed. Message keeps the last error so the caller's
    classifier still sees e.g. "rate limit" / 429."""

    def __init__(self, errors: list[tuple[str, BaseException]]):
        self.errors = errors
        last = errors[-1][1] if errors else None
        self.status_code = _status(last) if last else None
        summary = "; ".join(f"{name}: {type(e).__name__}: {str(e)[:200]}" for name, e in errors)
        super().__init__(f"All LLM providers failed ({summary})")


class FallbackChatModel(BaseChatModel):
    """Tries `candidates` in order; see module docstring."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    candidates: list[tuple[str, BaseChatModel]]
    cooldowns: dict[str, float] = Field(default_factory=lambda: COOLDOWNS)
    clock: Callable[[], float] = time.monotonic

    @property
    def _llm_type(self) -> str:
        return "fallback-chain"

    def _ordered(self) -> list[tuple[str, BaseChatModel]]:
        now = self.clock()
        ready = [c for c in self.candidates if self.cooldowns.get(c[0], 0) <= now]
        cooling = sorted(
            (c for c in self.candidates if self.cooldowns.get(c[0], 0) > now), key=lambda c: self.cooldowns[c[0]]
        )
        return ready + cooling

    def _record_failure(self, name: str, exc: BaseException) -> None:
        cool = cooldown_for(exc)
        if cool:
            self.cooldowns[name] = self.clock() + cool
        logger.warning(
            "LLM candidate %s failed (%s)%s: %s",
            name,
            type(exc).__name__,
            f", cooling down {cool:.0f}s" if cool else "",
            str(exc)[:300],
        )

    def _child_config(self, run_manager: AsyncCallbackManagerForLLMRun | None, name: str) -> dict:
        """Run each attempt as a child of this run (visible in LangSmith), tagged
        (metadata) so stream consumers can tell attempt tokens from re-emitted ones.
        LLM run managers have no get_child(), so this mirrors ParentRunManager's."""
        cfg: dict[str, Any] = {"run_name": name, "metadata": {FALLBACK_ATTEMPT_KEY: name}}
        if run_manager is not None:
            child = AsyncCallbackManager(handlers=[], parent_run_id=run_manager.run_id)
            child.set_handlers(run_manager.inheritable_handlers)
            child.add_tags(run_manager.inheritable_tags)
            child.add_metadata(run_manager.inheritable_metadata)
            cfg["callbacks"] = child
        return cfg

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        errors: list[tuple[str, BaseException]] = []
        for name, llm in self._ordered():
            stream = llm.astream(messages, stop=stop, config=self._child_config(run_manager, name), **kwargs)
            try:
                first = await anext(stream)
            except StopAsyncIteration:
                first = None
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 — any pre-token failure moves on
                self._record_failure(name, exc)
                errors.append((name, exc))
                continue

            self.cooldowns.pop(name, None)
            logger.info("LLM answered by %s", name)
            first_meta = {"llm_candidate": name}
            if first is None:
                yield ChatGenerationChunk(message=AIMessageChunk(content="", response_metadata=first_meta))
                return
            async for chunk in _prepend(first, stream):
                meta = {**chunk.response_metadata, **first_meta} if first_meta else chunk.response_metadata
                first_meta = {}
                gen = ChatGenerationChunk(
                    message=AIMessageChunk(content=chunk.content, response_metadata=meta, id=chunk.id)
                )
                if run_manager is not None and chunk.content:
                    await run_manager.on_llm_new_token(str(chunk.content), chunk=gen)
                yield gen
            return
        raise AllProvidersFailed(errors)

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        errors: list[tuple[str, BaseException]] = []
        for name, llm in self._ordered():
            try:
                msg = await llm.ainvoke(messages, stop=stop, config=self._child_config(run_manager, name), **kwargs)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._record_failure(name, exc)
                errors.append((name, exc))
                continue
            self.cooldowns.pop(name, None)
            logger.info("LLM answered by %s", name)
            out = AIMessage(content=msg.content, response_metadata={**msg.response_metadata, "llm_candidate": name})
            return ChatResult(generations=[ChatGeneration(message=out)])
        raise AllProvidersFailed(errors)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise NotImplementedError("FallbackChatModel is async-only")


async def _prepend(first, rest: AsyncIterator) -> AsyncIterator:
    yield first
    async for item in rest:
        yield item
