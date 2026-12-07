"""
Unit tests for routers/ws.py.

What these protect:
  - Provider selection never picks a cloud provider without a key.
"""

from routers.ws import _build_providers
from services.speaches import SpeachesService
from services.whisper_stt import WhisperService

# ─── Provider selection ──────────────────────────────────────────────────────


class TestBuildProviders:
    def test_defaults_are_all_local(self):
        p = _build_providers({})

        assert isinstance(p["stt"], WhisperService)
        assert isinstance(p["tts"], SpeachesService)
        assert "configurable" not in p["pipeline_config"]

    def test_cloud_choice_without_key_falls_back_to_local(self):
        p = _build_providers({"stt": "openai", "tts": "openai", "llm": "groq", "openai_api_key": "  "})

        assert isinstance(p["stt"], WhisperService)
        assert isinstance(p["tts"], SpeachesService)
        assert "configurable" not in p["pipeline_config"]

    def test_groq_with_key(self):
        p = _build_providers({"llm": "groq", "groq_api_key": "gsk_x", "groq_model": "openai/gpt-oss-120b"})

        cfg = p["pipeline_config"]["configurable"]
        assert cfg == {"llm_provider": "groq", "groq_api_key": "gsk_x", "llm_model": "openai/gpt-oss-120b"}

    def test_openai_with_key(self):
        from services.openai_stt import OpenAISTTService
        from services.openai_tts import OpenAITTSService

        p = _build_providers({"stt": "openai", "tts": "openai", "llm": "openai", "openai_api_key": "sk-x"})

        assert isinstance(p["stt"], OpenAISTTService)
        assert isinstance(p["tts"], OpenAITTSService)
        assert p["pipeline_config"]["configurable"]["llm_provider"] == "openai"
