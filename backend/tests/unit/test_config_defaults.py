"""`.env.example` and the defaults in config.py must say the same thing.

They drifted once (`ollama_model` defaulted to qwen3:8b while .env.example said
llama3.1:8b), so code and docs described a model nobody actually ran.
"""

from pathlib import Path

from config import Settings

# Repo root: backend/tests/unit/<this file>. In the dev.ps1 test container the
# file is mounted at /.env.example, which is the same relative position.
ENV_EXAMPLE = Path(__file__).resolve().parents[3] / ".env.example"
SECRET_SUFFIXES = ("_API_KEY",)


def example_values() -> dict[str, str]:
    values = {}
    for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines():
        line = line.split(" #", 1)[0].strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if not key.endswith(SECRET_SUFFIXES):
            values[key.strip()] = value.strip()
    return values


def test_env_example_is_found():
    assert ENV_EXAMPLE.is_file(), f"{ENV_EXAMPLE} missing (dev.ps1 test mounts it into the container)"


def test_env_example_matches_config_defaults():
    fields = Settings.model_fields
    mismatched = {
        key: (value, fields[key.lower()].default)
        for key, value in example_values().items()
        if key.lower() in fields and str(fields[key.lower()].default) != value
    }
    assert not mismatched, f".env.example value vs config.py default: {mismatched}"


def test_every_env_example_key_is_a_setting():
    unknown = [key for key in example_values() if key.lower() not in Settings.model_fields]
    assert not unknown, f"in .env.example but not in config.Settings: {unknown}"
