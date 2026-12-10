"""The app must not start with an LLM_FREE_CHAIN model that has not passed the eval with the current prompt."""

import asyncio
import json

import pytest

import main
from config import Settings, settings
from evals.passed_models import chain_models, check_free_chain, record, text_sha
from graph.nodes import SYSTEM_PROMPT

PROMPT = text_sha(SYSTEM_PROMPT)


def test_default_chain_has_passed_the_eval():
    # The shipped settings (and .env.example, which test_config_defaults keeps equal) start.
    check_free_chain(Settings(_env_file=None), PROMPT)


def test_chain_entries_resolve_like_production():
    defaults = {"groq": "g-default", "local": "llama"}
    assert chain_models("groq, gemini:x ,groq:q/m,local", defaults | {"gemini": "unused"}) == [
        "groq:g-default",
        "gemini:x",
        "groq:q/m",
        "local:llama",
    ]


def test_unevaluated_model_is_refused_with_the_eval_to_run(monkeypatch):
    monkeypatch.setattr(settings, "llm_free_chain", "groq,groq:brand/new-model")
    with pytest.raises(RuntimeError) as err:
        check_free_chain(settings, PROMPT)
    msg = str(err.value)
    assert "groq:brand/new-model: never passed" in msg
    assert "LLM eval" in msg and "passed_models.json" in msg and "--record" in msg
    assert "gpt-oss-20b" not in msg  # the evaluated one is not blamed


def test_changing_a_provider_default_model_needs_an_eval_too(monkeypatch):
    monkeypatch.setattr(settings, "llm_free_chain", "groq")
    monkeypatch.setattr(settings, "groq_model", "openai/gpt-oss-120b")
    with pytest.raises(RuntimeError, match="groq:openai/gpt-oss-120b"):
        check_free_chain(settings, PROMPT)


def test_a_model_that_passed_with_another_prompt_is_refused(monkeypatch, tmp_path):
    path = tmp_path / "passed.json"
    path.write_text(json.dumps({"groq:m": {"prompt_sha": "aaaaaaaaaaaa"}, "gemini:g": {"prompt_sha": "bbbbbbbbbbbb"}}))
    monkeypatch.setattr(settings, "llm_free_chain", "groq:m,gemini:g")
    with pytest.raises(RuntimeError) as err:
        check_free_chain(settings, "bbbbbbbbbbbb", path)
    assert "groq:m: passed with prompt aaaaaaaaaaaa, but the prompt is now bbbbbbbbbbbb" in str(err.value)
    assert "gemini:g" not in str(err.value)


async def test_app_refuses_to_start_after_a_prompt_change(monkeypatch):
    monkeypatch.setattr(main, "SYSTEM_PROMPT", SYSTEM_PROMPT + " Be brief.")
    with pytest.raises(RuntimeError, match="but the prompt is now"):
        async with main.lifespan(main.app):
            pass


@pytest.mark.asyncio
async def test_app_refuses_to_start(monkeypatch):
    monkeypatch.setattr(settings, "llm_free_chain", "gemini:unvetted")
    started = []

    def preload(name):
        started.append(name)
        return asyncio.sleep(0)

    monkeypatch.setattr(main.whisper_service, "preload", lambda: preload("whisper"))
    monkeypatch.setattr(main.SpeachesService, "preload_tts", lambda self: preload("tts"))
    with pytest.raises(RuntimeError, match="gemini:unvetted"):
        async with main.lifespan(main.app):
            pass
    assert not started  # refused before loading anything


def test_record_adds_passes_and_drops_failures(tmp_path):
    path = tmp_path / "passed.json"
    record("groq", "a", True, {"prompt_sha": "x"}, path)
    record("gemini", "b", True, {"prompt_sha": "y"}, path)
    record("groq", "a", False, {"prompt_sha": "z"}, path)
    assert json.loads(path.read_text(encoding="utf-8")) == {"gemini:b": {"prompt_sha": "y"}}
