# Tests

Fake only the system boundary (`fakes.py`: STT, TTS, the LLM via `nodes._get_llm`, fakeredis); our own code runs for real and tests assert what the client sees (WS messages in and out), so they survive refactors.
