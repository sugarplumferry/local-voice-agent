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


def build_pipeline():
    g = StateGraph(AgentState, context_schema=TurnIO)

    g.add_node("transcribe_node", transcribe_node)
    g.add_node("load_context_node", load_context_node)
    g.add_node("llm_response_node", llm_response_node)
    g.add_node("tts_node", tts_node)
    g.add_node("save_turn_node", save_turn_node)

    g.add_edge(START, "transcribe_node")
    g.add_conditional_edges("transcribe_node", after_transcribe, ["load_context_node", END])
    g.add_edge("load_context_node", "llm_response_node")
    g.add_edge("load_context_node", "tts_node")
    g.add_edge(["llm_response_node", "tts_node"], "save_turn_node")
    g.add_edge("save_turn_node", END)

    return g.compile()


pipeline = build_pipeline()
