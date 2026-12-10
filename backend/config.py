from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    ollama_base_url: str = "http://ollama:11434"
    ollama_model: str = "llama3.1:8b"

    # Speaches — TTS only
    speaches_base_url: str = "http://speaches:8000"
    tts_model: str = "speaches-ai/Kokoro-82M-v1.0-ONNX-fp16"
    tts_voice: str = "af_heart"

    # faster-whisper — runs directly inside the backend container
    whisper_model: str = "small"
    whisper_device: str = "auto"  # GPU when the container has one, else CPU
    whisper_compute_type: str = "auto"  # float16-class on GPU, int8 on CPU
    whisper_language: str = "en"

    redis_url: str = "redis://redis:6379"

    # Free-tier cloud LLMs, used when the browser picks "Free (auto)".
    # Chain entries: "provider" or "provider:model" (limits are per model, so a
    # second model of the same provider adds quota). Each *_API_KEY may hold
    # several comma-separated keys, but keys from one account share its limits
    # and add no quota. Providers without a key are skipped.
    # Groq first for speed (eval 2026-12-08: TTFT p50 0.52 s vs Gemini 3.9 s, all gates pass);
    # Gemini scored a little higher on corrections, so it is the first fallback.
    llm_free_chain: str = "groq,gemini,groq:qwen/qwen3.8-27b"
    # Judge for evals/review_traces.py. A bigger model than the one that answered,
    # so it is not grading its own homework; same "provider[:model]" format.
    judge_chain: str = "groq:openai/gpt-oss-120b,gemini"
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-20b"
    cerebras_api_key: str = ""
    cerebras_model: str = "gpt-oss-120b"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"  # 2.5 is closed to new users
    mistral_api_key: str = ""
    mistral_model: str = "mistral-small-latest"

    langchain_api_key: str = ""
    langchain_project: str = "local-voice-agent"
    langchain_tracing_v2: str = "true"


settings = Settings()
