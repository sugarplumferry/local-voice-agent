"""`run_eval --provider free` gates every model in LLM_FREE_CHAIN on its own.

Production falls back down the chain on a 429, so every entry answers learners. The
old `free` run went through the fallback model and only measured whichever entry
came first; gpt-oss-20b further down echoed the correction as its reply unnoticed.
The real eval (run_eval.main → llm_response_node → scoring) runs here; only the
LLM is fake, and how well it answers depends on the model name it was built for.
"""

import json
from collections import Counter
from collections.abc import Iterator

import pytest
from langchain_core.messages import AIMessage

import graph.nodes as nodes
from config import settings
from evals import passed_models, run_eval
from tests.fakes import RecordingChatModel

ANSWERS = {
    # case id -> reply of a model that does the job
    "tense-01": 'Nice!\nGRAMMAR: By the way, you could say: "I went to school yesterday."',
    "ok-01": "Sounds fun! What did you learn?",
}
CASES = ",".join(ANSWERS)


class ModelZoo:
    """Stands in for nodes._get_llm: "good-*" models answer right, "bad-*" models never correct."""

    def __init__(self) -> None:
        self.calls: Counter[str] = Counter()

    def __call__(self, config, **kwargs):
        model = config["configurable"]["llm_model"]
        case_id = config["run_name"].removeprefix("eval:")
        self.calls[model] += 1
        reply = ANSWERS[case_id] if model.startswith("good") else "Sounds fun!"
        messages: Iterator[AIMessage] = iter([AIMessage(content=reply)])
        return RecordingChatModel(messages=messages)


@pytest.fixture
def zoo(monkeypatch):
    z = ModelZoo()
    monkeypatch.setattr(nodes, "_get_llm", z)
    monkeypatch.setattr(settings, "groq_api_key", "k")
    monkeypatch.setattr(settings, "gemini_api_key", "k")
    monkeypatch.setattr(settings, "mistral_api_key", "")
    return z


async def run_chain(monkeypatch, tmp_path, chain: str) -> int:
    monkeypatch.setattr(settings, "llm_free_chain", chain)
    args = run_eval.parse_args(
        ["--provider", "free", "--only", CASES, "--rpm", "100000", "--out", str(tmp_path / "r.json")]
    )
    return await run_eval.main(args)


def reports(tmp_path) -> dict[str, bool]:
    return {p.stem: json.loads(p.read_text(encoding="utf-8"))["passed"] for p in tmp_path.glob("r_*.json")}


async def test_a_bad_model_after_a_good_one_fails_the_run(monkeypatch, tmp_path, zoo):
    code = await run_chain(monkeypatch, tmp_path, "gemini:good-model,groq:bad-model")

    assert code == 1
    assert zoo.calls == {"good-model": 2, "bad-model": 2}, "every chain entry must answer every case"
    assert reports(tmp_path) == {"r_gemini_good-model": True, "r_groq_bad-model": False}


async def test_a_chain_of_good_models_passes(monkeypatch, tmp_path, zoo):
    assert await run_chain(monkeypatch, tmp_path, "gemini:good-model,groq:good-too") == 0
    assert reports(tmp_path) == {"r_gemini_good-model": True, "r_groq_good-too": True}


async def test_entries_without_a_key_are_skipped_like_production(monkeypatch, tmp_path, zoo, capsys):
    assert await run_chain(monkeypatch, tmp_path, "mistral:bad-model,gemini:good-model") == 0
    assert "bad-model" not in zoo.calls
    assert "Skipped (no API key" in capsys.readouterr().out


def test_chain_targets_parses_provider_and_model():
    targets, skipped = run_eval.chain_targets(
        "groq, gemini:gemini-x ,groq:qwen/q,local,cerebras",
        {"groq": "k", "gemini": "k", "cerebras": None},
        {"local": "llama3.1:8b", "groq": "openai/gpt-oss-20b"},
    )
    assert targets == [
        ("groq", "openai/gpt-oss-20b"),
        ("gemini", "gemini-x"),
        ("groq", "qwen/q"),
        ("local", "llama3.1:8b"),
    ]
    assert skipped == ["cerebras"]


async def test_record_lists_passing_models_and_drops_failing_ones(monkeypatch, tmp_path, zoo):
    # The app refuses to start with a chain model missing from this list (passed_models.check_free_chain).
    passed_file = tmp_path / "passed.json"
    passed_file.write_text('{"groq:bad-model": {"note": "passed an older eval"}}', encoding="utf-8")
    monkeypatch.setattr(passed_models, "PASSED_FILE", passed_file)
    monkeypatch.setattr(run_eval, "load_cases", lambda only, split: [c for c in _all_cases() if c["id"] in ANSWERS])
    monkeypatch.setattr(settings, "llm_free_chain", "gemini:good-model,groq:bad-model")
    args = run_eval.parse_args(["--provider", "free", "--record", "--rpm", "100000", "--out", str(tmp_path / "r.json")])

    assert await run_eval.main(args) == 1
    recorded = json.loads(passed_file.read_text(encoding="utf-8"))
    assert list(recorded) == ["gemini:good-model"]
    assert recorded["gemini:good-model"]["cases"] == 2


async def test_record_refuses_a_partial_dataset():
    with pytest.raises(SystemExit, match="--record needs the full dataset"):
        await run_eval.main(run_eval.parse_args(["--record", "--only", "ok"]))
    with pytest.raises(SystemExit, match="--record needs the full dataset"):
        await run_eval.main(run_eval.parse_args(["--record", "--split", "dev"]))


def _all_cases() -> list[dict]:
    return [json.loads(line) for line in run_eval.CASES_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
