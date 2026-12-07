import os

# Must be set before any app module is imported so pydantic-settings picks them up.
os.environ.setdefault("OLLAMA_BASE_URL", "http://localhost:11434")
os.environ.setdefault("SPEACHES_BASE_URL", "http://localhost:8000")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379")
# Never send test traffic to LangSmith, even if the developer's shell has tracing on.
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGSMITH_TRACING"] = "false"
# Tests must never call a real provider, even when .env holds real keys.
for _provider in ("GROQ", "GEMINI", "MISTRAL", "CEREBRAS", "OPENAI"):
    os.environ[f"{_provider}_API_KEY"] = ""
os.environ.setdefault("LANGCHAIN_API_KEY", "dummy-key-for-tests")

import fakeredis.aioredis as fake_aioredis
import pytest
from httpx import ASGITransport, AsyncClient

from main import app
from services.redis_memory import RedisMemory


@pytest.fixture
async def client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


@pytest.fixture
def memory() -> RedisMemory:
    """A real RedisMemory backed by an in-process fake Redis."""
    mem = RedisMemory()
    mem._redis = fake_aioredis.FakeRedis(decode_responses=True)
    return mem


@pytest.fixture
def base_state() -> dict:
    """AgentState with a sentence that has a grammar error."""
    return {
        "messages": [],
        "current_input": "I goes to school yesterday.",
        "grammar_error": False,
        "feedback_text": None,
        "response_text": None,
        "node_timings": {},
        "session_id": "pytest-session",
        "audio_output": None,
        "skip_tts": False,
        "user_facts": [],
    }
