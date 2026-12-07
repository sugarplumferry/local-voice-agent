from typing import Annotated

from typing_extensions import TypedDict


def _merge_dicts(a: dict, b: dict) -> dict:
    return {**a, **b}


class AgentState(TypedDict):
    """Plain, traceable data for one turn. Every field a node reads or writes
    must be declared here, or LangGraph silently drops it.

    Raw audio and services do NOT belong here — they travel in TurnIO
    (graph/runtime.py) so they are never uploaded to LangSmith."""

    # Redis keys: short-term history per session, long-term facts per user
    session_id: str
    user_id: str
    # What the learner said (set by transcribe_node, or given in text-in mode)
    current_input: str
    # Context loaded by load_context_node
    messages: list[dict]
    user_facts: list[str]
    # LLM output, split at the GRAMMAR: marker
    response_text: str | None
    feedback_text: str | None
    grammar_error: bool
    # Which free-tier candidate answered (FallbackChatModel only, else None)
    llm_used: str | None
    # Per-node elapsed seconds — merged, because llm_response_node and tts_node
    # run in parallel and both report
    node_timings: Annotated[dict[str, float], _merge_dicts]
    # Seconds from audio arrival to each milestone (TurnIO.timeline), copied in
    # by save_turn_node: stt_done, transcript, context_loaded, llm_first_token,
    # first_sentence, first_audio, llm_done, tts_done
    timeline: dict[str, float]


def new_turn_state(session_id: str, user_id: str, current_input: str = "") -> AgentState:
    """Initial state for one turn. Leave current_input empty when the turn
    starts from audio (transcribe_node fills it in)."""
    return {
        "session_id": session_id,
        "user_id": user_id,
        "current_input": current_input,
        "messages": [],
        "user_facts": [],
        "response_text": None,
        "feedback_text": None,
        "grammar_error": False,
        "llm_used": None,
        "node_timings": {},
        "timeline": {},
    }
