"""
One voice turn as a LangGraph graph:

    transcribe ─(empty)─► END
        │
    load_context
        ├──► llm_response ──┐   run in parallel: the LLM pushes each finished
        └──► tts ───────────┤   sentence onto TurnIO.sentences, TTS speaks it
                            ▼
                        save_turn ─► END

The caller passes a TurnIO as the run context and reads the protocol messages
the nodes write with `stream_mode="custom"` (see graph/runtime.py); it only
forwards them and sends `done`.
"""

import functools

from langgraph.graph import END, START, StateGraph

from .nodes import (
    after_transcribe,
    llm_response_node,
    load_context_node,
    save_turn_node,
    transcribe_node,
    tts_node,
)
from .runtime import TurnIO
from .state import AgentState


class UndeclaredStateKey(KeyError):
    """A node returned a key AgentState doesn't declare; LangGraph would drop it silently."""


def declared_only(node):
    """Fail loudly instead of letting LangGraph drop an undeclared key (this lost
    `user_facts` once: d0de06b passed it, deb55de declared it)."""

    @functools.wraps(node)  # keeps the signature, so config/runtime are still injected
    async def checked(*args, **kwargs):
        update = await node(*args, **kwargs)
        unknown = set(update or {}) - set(AgentState.__annotations__)
        if unknown:
            raise UndeclaredStateKey(
                f"{node.__name__} returned {sorted(unknown)}: declare them in graph/state.py AgentState "
                "(and new_turn_state), or LangGraph drops them silently"
            )
        return update

    return checked


NODES = (transcribe_node, load_context_node, llm_response_node, tts_node, save_turn_node)


def build_pipeline():
    g = StateGraph(AgentState, context_schema=TurnIO)

    for node in NODES:  # add new nodes to NODES, not with g.add_node, so they get the check
        g.add_node(node.__name__, declared_only(node))

    g.add_edge(START, "transcribe_node")
    g.add_conditional_edges("transcribe_node", after_transcribe, ["load_context_node", END])
    g.add_edge("load_context_node", "llm_response_node")
    g.add_edge("load_context_node", "tts_node")
    g.add_edge(["llm_response_node", "tts_node"], "save_turn_node")
    g.add_edge("save_turn_node", END)

    return g.compile()


pipeline = build_pipeline()
