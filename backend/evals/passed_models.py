"""Which LLMs have passed the grammar eval, and the startup gate that uses it.

Production falls back down LLM_FREE_CHAIN whenever a model is rate-limited, so every
entry answers learners, and a model the eval never saw could go live just by being
listed. So the app refuses to start with a chain entry that is not in
passed_models.json. The "LLM eval" workflow
(run_eval --record) adds each model that passes every gate and removes each one that
fails, then commits the file.
"""

import hashlib
import json
from pathlib import Path

PASSED_FILE = Path(__file__).resolve().parent / "passed_models.json"


def chain_models(chain: str, default_models: dict[str, str]) -> list[str]:
    """ "provider:model" for every LLM_FREE_CHAIN entry, the same way production resolves
    it ("groq" → settings.groq_model; "local" → OLLAMA_MODEL). Entries without an API key
    are included: adding the key later would put the model live with no new deploy."""
    out = []
    for entry in (e.strip() for e in chain.split(",") if e.strip()):
        provider, _, model = entry.partition(":")
        out.append(f"{provider}:{model or default_models.get(provider, '')}")
    return out


def text_sha(text: str) -> str:
    """The short sha run_eval stores as prompt_sha / dataset_sha."""
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def load_passed(path: Path | None = None) -> dict:
    try:
        return json.loads((path or PASSED_FILE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def check_free_chain(settings, prompt_sha: str, path: Path | None = None) -> None:
    """Raise RuntimeError, naming each model and the eval to run, if any LLM_FREE_CHAIN model
    has not passed the grammar eval with the current SYSTEM_PROMPT (`prompt_sha`)."""
    defaults = {"local": settings.ollama_model}
    defaults |= {k.removesuffix("_model"): v for k, v in settings.model_dump().items() if k.endswith("_model")}
    passed = load_passed(path)
    problems = []
    for m in chain_models(settings.llm_free_chain, defaults):
        if m not in passed:
            problems.append(f"  - {m}: never passed")
        elif passed[m].get("prompt_sha") != prompt_sha:
            was = passed[m].get("prompt_sha")
            problems.append(f"  - {m}: passed with prompt {was}, but the prompt is now {prompt_sha}")
    if not problems:
        return
    raise RuntimeError(
        "\n".join(
            [
                f"{len(problems)} LLM_FREE_CHAIN model(s) have not passed the grammar eval with the current prompt:",
                *problems,
                "Every chain model answers learners when the ones before it are rate-limited, and a prompt that "
                "works for one model can break another, so each model must pass with the prompt it will run. "
                "Results are in backend/evals/passed_models.json.",
                "Fix: run the 'LLM eval' workflow (GitHub → Actions → LLM eval, provider=free), which records "
                "the models that pass and commits the list; then pull and restart. Locally: cd backend && "
                "python -m evals.run_eval --provider free --record, then commit passed_models.json.",
                "While tuning a prompt use --split dev (no --record); record once it is done.",
                "Or remove the model from LLM_FREE_CHAIN in .env.",
            ]
        )
    )


def record(provider: str, model: str, passed: bool, meta: dict, path: Path | None = None) -> None:
    """Add a model that passed every gate (with where the evidence came from); remove one that failed."""
    data = load_passed(path)
    key = f"{provider}:{model}"
    if passed:
        data[key] = meta
    else:
        data.pop(key, None)
    (path or PASSED_FILE).write_text(
        json.dumps(dict(sorted(data.items())), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
