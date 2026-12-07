# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Local, real-time voice English-practice agent: browser mic → FastAPI WebSocket → faster-whisper STT → LangGraph/LLM (reply + grammar correction) → sentence-level TTS → browser playback. Everything runs in Docker Compose (Ollama, Speaches/Kokoro TTS, Redis, backend, nginx frontend).

## Commands

All dev commands go through `dev.ps1` (`dev.bat <cmd>` is a wrapper). Run from the repo root.

| Command | When |
|---|---|
| `.\dev.ps1 up` / `down` / `ps` | Start / stop / status of all containers |
| `.\dev.ps1 logs` | Follow backend logs |
| `.\dev.ps1 rebuild` | After `backend/requirements.txt` or `Dockerfile` changes |
| `.\dev.ps1 restart` | After `.env` changes |
| `.\dev.ps1 frontend` | After `frontend/nginx.conf` changes |
| `.\dev.ps1 studio` | LangGraph Studio on :2024 (uses `backend/langgraph.json` → `graph.pipeline:pipeline`) |
| `.\dev.ps1 test` | Lint + format check + all tests, same as CI (throwaway container; stack need not be up) |
| `.\dev.ps1 phone` / `phone-stop` | Containers + ngrok tunnel on :3000 (mobile needs HTTPS for mic) / stop both |
| `.\dev.ps1 ngrok` / `ngrok-stop` | Tunnel only, for an already-running stack |

From Claude Code's `!` prompt (bash), call it as `powershell -ExecutionPolicy Bypass -File dev.ps1 <cmd>`.

**`phone` exposes the app to the internet with no auth** (ports are otherwise bound to 127.0.0.1). Anyone with the URL can use the local model. Stop the tunnel when done.

Hot reload: `backend/*.py` is volume-mounted and uvicorn runs with `--reload`; `frontend/*` is served straight from a volume, so just refresh the browser. App is at http://localhost:3000; backend directly at :8080.

First run: `docker exec voice-agent-ollama ollama pull llama3.1:8b`.

### Tests, lint and eval

Three layers, all under `backend/`:

| Layer | Where | Calls real services? | Runs in CI |
|---|---|---|---|
| Unit | `tests/unit/` — pure logic: marker split, retry policy, sentence splitting, memory, Whisper filter, eval scoring | No | Every push / PR |
| Integration | `tests/integration/` — the real `/ws` handler + real LangGraph pipeline; only STT/TTS/LLM/Redis are faked (`tests/fakes.py`) | No | Every push / PR |
| LLM eval | `evals/` — 60 labelled learner sentences through the real `llm_response_node` | **Yes** | Manual (`.github/workflows/eval.yml`) |

```powershell
.\dev.ps1 test                                                      # everything CI runs
cd backend; python -m pytest tests/unit/test_llm_node.py -k marker   # one area (local venv with requirements-test.txt)
docker compose run --rm --no-deps backend python -m evals.run_eval   # eval on local Ollama (needs `docker compose up -d ollama`)
docker compose run --rm --no-deps backend python -m evals.run_eval --provider groq       # or gemini / mistral / cerebras / free; keys from .env
```

Cloud eval runs are throttled (`--rpm`, default 20) and wait out 429s instead of scoring them as failures. A rate limit says nothing about quality. `--provider free` evaluates the production chain; the report's `answered_by` shows which provider produced each answer.

- `conftest.py` sets env vars **before** importing `main` (`config.settings` is built at import) and forces LangSmith tracing off.
- Fakes sit only at the system boundary (`FakeSTT`, `FakeTTS`, `ScriptedLLM` built on LangChain's `GenericFakeChatModel`, fakeredis). Don't mock our own functions; test what the client sees (WS messages in/out) so tests survive refactors such as moving ws.py logic into the graph.
- `FakeSTT` treats the audio bytes as the transcript; `b"<silence>"`, `b"<error>"` and `b"slow:<text>"` are control inputs.
- Eval scoring is rule-based (`evals/scoring.py`): precision / recall / false-positive rate of grammar detection, correction accuracy against `fix` rules in `grammar_cases.jsonl`, format compliance, leak rate, reply length, TTFT and total latency. `THRESHOLDS` are the quality gates (exit code 1 on failure). Reports go to `evals/reports/` (gitignored) and record `prompt_sha` / `dataset_sha` so runs are comparable.
- Coverage (`backend/.coveragerc`, branch coverage, `run_eval.py` and tests excluded) runs in CI and `dev.ps1 test`; CI fails below `fail_under` (85%, currently ~90%) and posts the per-file table to the run summary. Use the report to find untested risky paths, not to chase 100%: thin HTTP wrappers (`speaches.py`, `ollama.py`) and Whisper model loading are intentionally low.
- `frontend/` has no build step and no tests; CI runs `node --check` on every JS file.

## Architecture

### The real flow lives in `backend/routers/ws.py`, not the graph

`graph/pipeline.py` is a linear 3-node graph: `transcribe_node` → `llm_response_node` → `tts_node`. Most of the real-time behaviour is orchestrated by `_handle_utterance` in `ws.py`:

1. **STT** runs *outside* the graph. `stt_service.transcribe_streaming()` yields segments, and each one is sent as `transcript_update`. `transcribe_node` only records the timing that ws.py passes in.
2. If the frontend reports `voice_state.active=true`, finalization waits (`_wait_user_silent`) until the user pauses. Then `transcript` is sent.
3. **History** is loaded with `RedisMemory.get_relevant_messages` (last 4 turns + up to 3 keyword-relevant older turns). **User facts** are loaded from `user:<user_id>:facts`. Both go into `AgentState`.
4. **The graph runs with `astream_events(version="v2")`.** ws.py intercepts `on_chat_model_stream` events from `llm_response_node` and does three things: streams `token` messages, cuts complete sentences with `_pop_sentences` (a sentence can end mid-chunk), and pushes each sentence onto an ordered `tts_queue`. A single `_tts_runner` turns the queue into `audio` messages (base64 WAV), so TTS overlaps with LLM generation. `skip_tts=True` makes the in-graph `tts_node` a no-op.
5. After the stream ends: `add_turn` to Redis, then a fire-and-forget `_extract_and_store_facts` task. That task makes one LLM extraction call returning JSON facts, then an LLM dedup call per fact returning ADD / SKIP / REPLACE:N.

### Grammar correction is a marker in the single LLM reply

There is no separate grammar node any more, so the README diagram is outdated. `SYSTEM_PROMPT` in `graph/nodes.py` tells the model to append `\nGRAMMAR: …`. `GRAMMAR_MARKER` is shared by both files:
- `nodes.split_grammar_feedback` splits the final text into `response_text` and `feedback_text` (the eval uses the same function).
- `ws.py` keeps back the last `len(GRAMMAR_MARKER)-1` streamed chars so a partial marker never reaches the chat bubble or TTS. It sends `feedback` when the node ends and suppresses a correction that repeats the previous one.

If you change the marker or the prompt format, update both sides, then run the eval and compare against the previous report.

### Providers are chosen per connection

The client sends `init_session {session_id, user_id, settings}`. `_build_providers` then picks:
- **STT:** `whisper_service` (local) or `OpenAISTTService`.
- **TTS:** `SpeachesService` or `OpenAITTSService`.
- **LLM config:** the choice is passed through LangGraph `configurable` (`llm_provider`, keys, `llm_model`). `nodes._get_llm` reads it and builds ChatOllama, ChatOpenAI or ChatGroq.

API keys come from the browser's localStorage and are never stored on the server, **except** the free-tier chain (`llm_provider="free"`, "Free (auto)" in the UI), whose keys live in `.env` (`GROQ_API_KEY`, `GEMINI_API_KEY`, `MISTRAL_API_KEY`, `CEREBRAS_API_KEY`, comma-separated for several keys; order in `LLM_FREE_CHAIN`). Any new STT/TTS service must implement `transcribe_streaming(bytes, language=)` or `text_to_speech(text) -> bytes`.

### Free-tier fallback chain (`graph/llm_router.py`)

`FallbackChatModel` is a normal LangChain chat model wrapping one candidate per key. `LLM_FREE_CHAIN` entries are `provider` or `provider:model`; free-tier limits are per model, so a second model of the same provider is a separate quota. Several keys from one account share the account's limits, so they don't add quota. Before the first token, any failure moves to the next candidate; a 429 also puts that candidate on cooldown for the time the provider asked for ("try again in 2s", `retry-after`, Gemini `retryDelay`; default 30s), 401/402/403/404 for 10 min (bad key, no plan, model retired). After the first token, errors are raised (never splice two providers' replies). Cooldowns live in the module-level `COOLDOWNS`, shared across instances, because `_get_llm` builds a new chain per call. Each attempt is a child run with metadata `llm_candidate`, so LangSmith shows which provider failed and which answered. ws.py drops stream events carrying that key, otherwise every token would reach the browser twice (the outer model re-emits them). Cerebras, Gemini and Mistral go through `ChatOpenAI` with their OpenAI-compatible `base_url`.

### Barge-in

When a new binary utterance arrives while a task is still running, ws.py:
1. sends `stop_playback`,
2. cancels the task and awaits it,
3. starts the new one.

`_handle_utterance` catches `CancelledError`, drains `tts_queue`, and re-raises. LLM retry (`_classify_llm_error`) treats `CancelledError` as `hard`, so it is never retried. Keep new awaits cancellation-safe.

**Cancelling an asyncio task does not stop work running in a thread.** Whisper runs on a single-worker executor; `transcribe_streaming` sets a `threading.Event` in its `finally` so an abandoned job stops between segments. Without it, each barge-in left a job running and the UI got stuck on "transcribing" behind the backlog. Any new executor-based service needs the same pattern (covered by `tests/unit/test_whisper_stt.py`).

### State / identity

- `SESSION_ID` is a new UUID on every page load and scopes `session:<id>:messages`: 50 turns, 7-day TTL.
- `USER_ID` is persisted in localStorage (`voice_agent_user_id`) and scopes long-term facts: 30 max, 90-day TTL.
- Any new field passed into the graph **must be declared in `graph/state.py` `AgentState`**, or LangGraph silently drops it. This already happened with `user_facts`.

### WebSocket protocol

The protocol is documented in the `ws.py` module docstring. The frontend handles it in the `switch (msg.type)` in `frontend/app.js`. VAD runs in an AudioWorklet (`vad-processor.js`) and is configured through `port.postMessage({type:"config", …})`. `audio-buffer.js` encodes the WAV that is sent as one binary frame per utterance. `routers/{chat,speak,transcribe,health}.py` are standalone REST endpoints; the voice UI only uses `/ws`.

## Gotchas

- **Files have been silently truncated before.** An NTFS/edit-sync issue cut off the ends of `nodes.py`, `ws.py` and `app.js` (see commits `69ddb02`, `2465f5c`). After editing a large file, check that its tail is intact, e.g. `node --check` for JS or `python -m py_compile` for Python.
- `config.py` defaults `ollama_model` to `qwen3:8b`, but `.env.example` sets `llama3.1:8b`. The value in `.env` wins.
- `_reference/` is gitignored, private prototype code. Don't modify it, and don't treat it as part of the app.

## Conventions

- **Python:** 3.11 (Docker image and CI). `ruff` is the linter and formatter (`backend/ruff.toml`, line length 120); CI fails on `ruff check` or `ruff format --check`. Use built-in generics and `X | None`, not `Optional`.
- **Async:** no blocking calls inside `async def` (ruff `ASYNC` rules). CPU-bound or blocking work goes to an executor and must be cancellable (see Barge-in).
- **Tests are part of done:** a behaviour change comes with a test that fails without it; a bug fix comes with a regression test. `.\dev.ps1 test` must pass before committing.
- **Prompt / model changes:** run `evals.run_eval` before and after and put both headline numbers (recall, false-positive rate, correction accuracy, TTFT p50) in the commit message. Don't loosen `THRESHOLDS` to make a run pass without saying why.
- **Eval dataset:** add a case whenever a real conversation shows a wrong or missed correction. Labels must be unambiguous; the dataset tests reject a `fix` rule that the original mistake would pass.
- **Commits:** Conventional Commits (`feat(scope):`, `fix(scope):`, `test:`, `docs:`, `ci:`, `style:`). Commit to `master` directly; no feature branches unless asked.
