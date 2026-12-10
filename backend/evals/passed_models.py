"""Which LLMs have passed the grammar eval, and the startup gate that uses it.

Production falls back down LLM_FREE_CHAIN whenever a model is rate-limited, so every
entry answers learners, and a model the eval never saw could go live just by being
listed. So the app refuses to start with a chain entry that is not in
passed_models.json. The "LLM eval" workflow
(run_eval --record) adds each model that passes every gate and removes each one that
fails, then commits the file.
"""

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


def load_passed(path: Path | None = None) -> dict:
    try:
        return json.loads((path or PASSED_FILE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def check_free_chain(settings, path: Path | None = None) -> None:
    """Raise RuntimeError, naming each unevaluated model and the eval to run, if any
    LLM_FREE_CHAIN model is missing from passed_models.json."""
    defaults = {"local": settings.ollama_model}
    defaults |= {k.removesuffix("_model"): v for k, v in settings.model_dump().items() if k.endswith("_model")}
    passed = load_passed(path)
    missing = [m for m in chain_models(settings.llm_free_chain, defaults) if m not in passed]
    if not missing:
        return
    lines = [
        f"LLM_FREE_CHAIN contains {len(missing)} model(s) that have not passed the grammar eval: " + ", ".join(missing),
        "Every chain model answers learners when the ones before it are rate-limited, so each must pass "
        "the eval on its own. "
        "Passing models are listed in backend/evals/passed_models.json.",
        "Fix: run the 'LLM eval' workflow (GitHub → Actions → LLM eval) for each model; it records the "
        "ones that pass every gate and commits the list. Then pull and restart.",
    ]
    for m in missing:
        provider, _, model = m.partition(":")
        lines.append(f"  - {m}: provider={provider}, model={model}  (or provider=free to run the whole chain)")
    lines.append("Or remove the model from LLM_FREE_CHAIN in .env.")
    raise RuntimeError("\n".join(lines))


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
