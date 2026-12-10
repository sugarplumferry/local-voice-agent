"""Repo-wide contracts that used to be rules in CLAUDE.md. Each test names the
mistake it stops and fails with what to do instead."""

import ast
import os
import typing
from pathlib import Path

import numpy as np

from graph.nodes import SYSTEM_PROMPT
from graph.reply_stream import GRAMMAR_MARKER
from graph.state import AgentState

BACKEND = Path(__file__).resolve().parents[2]


# --- the prompt asks for the marker the parser looks for ---------------------


def test_system_prompt_asks_for_the_marker_the_streamer_splits_on():
    # The prompt is built from GRAMMAR_MARKER; if someone writes the marker into the
    # prompt by hand again, changing one would silently stop corrections from parsing.
    assert GRAMMAR_MARKER.strip() in SYSTEM_PROMPT, (
        "SYSTEM_PROMPT must ask for GRAMMAR_MARKER (graph/reply_stream.py); build it from the constant"
    )


# --- raw audio never enters traced state --------------------------------------

AUDIO_TYPES = (bytes, bytearray, memoryview, np.ndarray)


def _contains_audio_type(tp) -> bool:
    if isinstance(tp, type) and issubclass(tp, AUDIO_TYPES):
        return True
    return any(_contains_audio_type(arg) for arg in typing.get_args(tp))


def test_agent_state_holds_no_audio():
    # AgentState is traced to LangSmith; audio and other binary data belong in TurnIO.
    offenders = {
        name: tp
        for name, tp in typing.get_type_hints(AgentState, include_extras=True).items()
        if _contains_audio_type(tp)
    }
    assert not offenders, f"binary fields in AgentState (traced!): {offenders}; put them in TurnIO (graph/runtime.py)"


# --- cancellation is never swallowed ------------------------------------------


def _catches_base_exception(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:  # bare `except:`
        return True
    names = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
    return any(isinstance(n, ast.Name) and n.id == "BaseException" for n in names)


def _reraises_cancellation(handler: ast.ExceptHandler) -> bool:
    """Either an unconditional `raise` in the handler body, or a first statement
    `if isinstance(exc, ...CancelledError): ... raise`. A `raise` somewhere further
    down does not count: it may sit on a path a CancelledError never takes."""
    if any(isinstance(stmt, ast.Raise) for stmt in handler.body):
        return True
    first = handler.body[0]
    return (
        isinstance(first, ast.If)
        and "CancelledError" in ast.dump(first.test)
        and any(isinstance(stmt, ast.Raise) for stmt in first.body)
    )


def _source_files():
    # Prune while walking: rglob would descend into .venv (tens of thousands of files),
    # which over Docker's bind mount on Windows takes longer than the test timeout.
    for root, dirs, files in os.walk(BACKEND):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in {"tests", "__pycache__"}]
        yield from (Path(root) / f for f in files if f.endswith(".py"))


def test_handlers_that_catch_cancellation_reraise():
    # `except BaseException` and bare `except:` also catch asyncio.CancelledError. Swallowing
    # it breaks barge-in: the cancelled turn keeps running and the new one queues behind it.
    offenders = []
    for path in _source_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ExceptHandler)
                and _catches_base_exception(node)
                and not _reraises_cancellation(node)
            ):
                offenders.append(f"{path.relative_to(BACKEND)}:{node.lineno}")
    assert not offenders, (
        f"handlers that catch CancelledError without re-raising: {offenders}. "
        "Catch Exception instead, or make the handler's first statement "
        "`if isinstance(exc, asyncio.CancelledError): raise` (see graph/nodes.py llm_response_node)."
    )


def test_the_cancellation_check_sees_source_files():
    assert any(p.name == "nodes.py" for p in _source_files())
