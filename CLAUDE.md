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
| `.\dev.ps1 test` | Everything CI runs: file check, lint, format, all tests with coverage (throwaway container; stack need not be up) |
| `.\dev.ps1 e2e` | Real Chromium against the running stack: fake mic speaks a sentence, checks transcript, reply, correction, playback (`e2e/`) |
| `.\dev.ps1 review` | LLM judge over the last 24 h of real conversations in LangSmith; writes scores back, opens the HTML report |
| `.\dev.ps1 phone` / `phone-stop` | Containers + ngrok tunnel on :3000 (mobile needs HTTPS for mic) / stop both |
| `.\dev.ps1 ngrok` / `ngrok-stop` | Tunnel only, for an already-running stack |

From Claude Code's `!` prompt (bash), call it as `powershell -ExecutionPolicy Bypass -File dev.ps1 <cmd>`. Bash expands `$` inside double quotes, so don't pass PowerShell code to `powershell -Command "…"` from bash.

**`phone` exposes the app to the internet with no auth** (ports are otherwise bound to 127.0.0.1). Anyone with the URL can use the local model. Stop the tunnel when done.

Hot reload: `backend/*.py` is volume-mounted and uvicorn runs with `--reload`; `frontend/*` is served straight from a volume, so just refresh the browser. App is at http://localhost:3000; backend directly at :8080.

First run: `docker exec voice-agent-ollama ollama pull llama3.1:8b`.

### Tests, lint and eval

Three layers under `backend/`, plus a browser E2E test in `e2e/`:

| Layer | Where | Calls real services? | Runs in CI |
|---|---|---|---|
| Unit | `tests/unit/`: pure logic | No | Every push / PR |
| Integration | `tests/integration/`: the real `/ws` handler + real LangGraph pipeline; only STT/TTS/LLM/Redis are faked (`tests/fakes.py`) | No | Every push / PR |
| LLM eval | `evals/`: labelled learner sentences through the real `llm_response_node` | **Yes** | Manual (`.github/workflows/eval.yml`) |
| E2E | `e2e/` (Playwright): real Chromium, real stack; only the mic is fake | **Yes** (stack up) | Manual (`dev.ps1 e2e`) |

```powershell
.\dev.ps1 test                                                      # everything CI runs
cd backend; python -m pytest tests/unit/test_llm_node.py -k marker   # one area (local venv with requirements-test.txt)
docker compose run --rm --no-deps backend python -m evals.run_eval   # eval on local Ollama (needs `docker compose up -d ollama`)
docker compose run --rm --no-deps backend python -m evals.run_eval --provider groq       # or gemini / mistral / cerebras / free; keys from .env
docker compose run --rm --no-deps backend python -m evals.latency_bench --label x --compare evals/reports/latency_y.json   # latency A/B (stack up)
```

- `conftest.py` sets env vars **before** importing `main` (`config.settings` is built at import) and forces LangSmith tracing off.
- Fakes sit only at the system boundary (`FakeSTT`, `FakeTTS`, `ScriptedLLM`, fakeredis). Don't mock our own functions; test what the client sees (WS messages in/out) so tests survive refactors. Node unit tests pass a LangGraph `Runtime` whose `stream_writer` records messages (`turn_with()` in `test_llm_node.py`).
- Fake control inputs: `FakeSTT` treats the audio bytes as the transcript (`b"<silence>"`, `b"<error>"`, `b"slow:<text>"`, `b"a|b"` for segments); a `ScriptedLLM` reply can contain `<pause>` (1 s stop mid-stream); `FakeTTS` takes `<slow-tts>` and `<tts-fail>`.
- **Eval** (`evals/run_eval.py`, scoring rules in `evals/scoring.py`): `THRESHOLDS` are the quality gates (exit code 1 on failure). Reports go to `evals/reports/` (gitignored) with `prompt_sha` / `dataset_sha` so runs are comparable. Cloud runs are throttled (`--rpm`) and wait out 429s: a rate limit says nothing about quality. `--provider free` evaluates the production chain.
- **Trace review** (`evals/review_traces.py`, logic in `evals/trace_review.py`): a bigger judge model (`JUDGE_CHAIN`) labels real LangSmith turns, flags unclear input (fragment, Whisper mishearing or hallucination, which must not be corrected) and wrong corrections, and writes scores back to the trace. `--calibrate <eval report>` measures how far the judge agrees with the rules. When it flags a real mistake, add the case to `grammar_cases.jsonl`; when it flags a Whisper hallucination, add the phrase to `_HALLUCINATION_PHRASES`.
- **Latency:** `TurnIO.mark()` records a per-turn `timeline` (seconds since the audio reached the server); it is traced and sent in `done`. `first_audio` is the headline number. The browser's VAD silence window (Silence slider) comes before it and is not included. `evals/latency_bench.py` replays fixed spoken sentences through the real stack: measure before and after any change meant to make it faster. Whisper runs on the GPU (`deploy` in `docker-compose.yml`, CUDA libs in the Dockerfile); Kokoro TTS stays on the CPU because the GPU image measured no faster.
- Coverage (`backend/.coveragerc`): CI fails below `fail_under`. Use it to find untested risky paths, not to chase 100%: thin HTTP wrappers (`speaches.py`, `ollama.py`) and Whisper model loading are intentionally low.
- **E2E** (`e2e/`): Chromium's fake capture device plays a WAV as the mic (`--use-file-for-fake-audio-capture=…%noloop`, a launch flag, so one sentence per spec file via top-level `test.use`). `global-setup.js` checks `/health` and synthesizes every sentence in `sentences.js` with Speaches into `e2e/.audio/`. Tests read the server's WS messages (`helpers.watchApp`) and count `AudioBufferSourceNode.start` to prove playback. Assert plumbing (bubbles, marker kept out of the reply, audio, back to "Listening…"), not reply quality: that is the eval's job.
- `frontend/` has no build step. UI decisions (is this the learner or the agent's echo; does an utterance continue the turn; which server messages are stale) live in `frontend/turn-policy.js`, which has no DOM, so `node --test "frontend/tests/*.test.js"` covers them (CI and `dev.ps1 test`). `vad-processor.js` is tested in a fake worklet scope. Put new decisions there, not in `app.js`.

## Architecture

### One voice turn is one LangGraph run

`graph/pipeline.py`:

```
transcribe ─(empty)─► END
    │
load_context ──► llm_response ──┐   (parallel)
             └─► tts ───────────┤
                                ▼
                            save_turn ─► END
```

1. **`transcribe_node`** streams Whisper segments as `transcript_update`. If the frontend reports `voice_state.active=true`, it waits (`runtime.wait_user_silent`) until the user pauses, then sends `transcript`. An empty transcript (silence, filtered hallucination) routes to END without an LLM call. If `current_input` is already set (text-in mode: Studio, `/chat`), it does nothing.
2. **`load_context_node`**: recent and keyword-relevant history from Redis, plus the user's long-term facts.
3. **`llm_response_node`** streams the reply through `ReplyStreamer` (`graph/reply_stream.py`): it sends `token` messages, puts each finished sentence on `TurnIO.sentences` (the first one cut at its first clause of 3+ words, so the first audio is short), and at the end sends `feedback`. Its `finally` always puts `None` on the queue, so `tts_node` cannot hang when the LLM fails.
4. **`tts_node`** runs **in parallel** with the LLM node. It turns queued sentences into `audio` messages (base64 WAV) in order, so speech starts while the model is still writing. A failed sentence is skipped.
5. **`save_turn_node`**: saves the turn to Redis, then starts fact extraction (`graph/facts.py`) as a fire-and-forget task.

**How nodes reach the client: LangGraph's run context and stream writer (`graph/runtime.py`).** The caller builds one `TurnIO` per turn and runs `pipeline.astream(state, config, context=turn, stream_mode=["custom", "values"])` (the graph declares `context_schema=TurnIO`). `TurnIO` holds the audio bytes, the STT/TTS services, the sentence queue and the per-connection `session` dict (`user_speaking`, `last_feedback`, updated by the websocket loop while the graph runs). Nodes take `runtime: Runtime[TurnIO] | None = None`, get both with `turn_io(runtime)`, and write protocol-shaped dicts (`{"type": "token", ...}`) with `runtime.stream_writer`; `ws.py` forwards each `custom` chunk as-is, adding only `stop_playback`, `error` and `done`.
- Audio and services stay out of `AgentState` on purpose: state is traced, and raw audio must never go to LangSmith. Non-serializable per-turn things (audio, services, queues, callbacks) go in `TurnIO`.
- New graph nodes go in `pipeline.NODES` (see the rule table). Build initial state with `new_turn_state()`.
- Without a context (Studio) STT/TTS are skipped but `token` / `feedback` still stream, so Studio shows them live. A direct node call (the eval) passes no runtime and nothing is written. Studio runs in text-in mode: give `current_input`, `session_id`, `user_id`.

### Grammar correction is a marker in the single LLM reply

There is no separate grammar node. `SYSTEM_PROMPT` in `graph/nodes.py` tells the model to append `\nGRAMMAR: …`; `GRAMMAR_MARKER` lives in `graph/reply_stream.py`.
- `ReplyStreamer` keeps back the last `len(GRAMMAR_MARKER)-1` streamed chars until the next chunk shows whether they start a marker, so no part of the marker or the correction reaches the chat bubble or TTS.
- `nodes.split_grammar_feedback` splits the final text into `response_text` and `feedback_text` (the eval uses the same function). `llm_response_node` suppresses a correction identical to the previous one on the same connection.

If you change the marker or the prompt format, update both, then run the eval and compare against the previous report.

### Providers are chosen per connection

The client sends `init_session {session_id, user_id, settings}`. `_build_providers` then picks:
- **STT:** `whisper_service` (local) or `OpenAISTTService`.
- **TTS:** `SpeachesService` or `OpenAITTSService`.
- **LLM config:** the choice is passed through LangGraph `configurable` (`llm_provider`, keys, `llm_model`). `nodes._get_llm` reads it and builds ChatOllama, ChatOpenAI or ChatGroq.

API keys come from the browser's localStorage and are never stored on the server, **except** the free-tier chain (`llm_provider="free"`, "Free (auto)" in the UI), whose keys live in `.env` (`GROQ_API_KEY`, `GEMINI_API_KEY`, `MISTRAL_API_KEY`, `CEREBRAS_API_KEY`, comma-separated for several keys; order in `LLM_FREE_CHAIN`). Any new STT/TTS service must implement `transcribe_streaming(bytes, language=)` or `text_to_speech(text) -> bytes`.

### Free-tier fallback chain (`graph/llm_router.py`)

`FallbackChatModel` is a normal LangChain chat model wrapping one candidate per key; `LLM_FREE_CHAIN` entries are `provider` or `provider:model`.
- Free-tier limits are per model, so a second model of the same provider is a separate quota. Several keys from one account share the account's limits and don't add quota.
- Before the first token, any failure moves to the next candidate. A 429 puts the candidate on cooldown for as long as the provider asked; 401/402/403/404 (bad key, no plan, model retired) for longer. After the first token, errors are raised: never splice two providers' replies.
- Cooldowns live in the module-level `COOLDOWNS`, shared across instances, because `_get_llm` builds a new chain per call.
- `llm_response_node` iterates the outer model's `astream`, so it sees each token once. Anything that listens to callback events instead (`astream_events`) sees every token twice, because the outer model re-emits the inner one's.
- Each attempt is a child run with metadata `llm_candidate`, so LangSmith shows which provider failed and which answered.

### Barge-in

When a new binary utterance arrives while a task is still running, ws.py:
1. sends `stop_playback`,
2. cancels the task and awaits it,
3. starts the new one.

On the client, `EchoGate` (`turn-policy.js`) decides whether mic activity is the learner: while the agent is audible, only a voice `ECHO_MARGIN_DB` above the VAD threshold for `BARGE_IN_MS` cuts it off, and an utterance that began during playback without doing so is dropped as echo. `TurnTracker` makes a pause before the agent speaks a continuation (combined audio resent, same bubbles), and drops messages from the replaced run until `stop_playback`.

Cancelling the task cancels the graph run, and LangGraph cancels the running nodes (both parallel ones included). LLM retry (`_classify_llm_error`) treats `CancelledError` as `hard`, so it is never retried. Keep new awaits cancellation-safe, and never catch `BaseException` in a node without re-raising `CancelledError`.

**Cancelling an asyncio task does not stop work running in a thread.** Whisper runs on a single-worker executor; `transcribe_streaming` sets a `threading.Event` in its `finally` so an abandoned job stops between segments. Without it, each barge-in left a job running and the UI got stuck on "transcribing" behind the backlog. Any new executor-based service needs the same pattern.

### State / identity

- `SESSION_ID` is a new UUID on every page load and scopes short-term history (`session:<id>:messages`).
- `USER_ID` is persisted in localStorage (`voice_agent_user_id`) and scopes long-term facts (`user:<id>:facts`). Limits and TTLs are constants in `services/redis_memory.py`.

### WebSocket protocol

The protocol is documented in the `ws.py` module docstring. The frontend handles it in the `switch (msg.type)` in `frontend/app.js`. VAD runs in an AudioWorklet (`vad-processor.js`) and is configured through `port.postMessage({type:"config", …})`. `audio-buffer.js` encodes the WAV that is sent as one binary frame per utterance. The voice UI only uses `/ws`. `routers/chat.py` (`POST /chat`) runs the same graph in text-in mode and turns the streamed messages into SSE events; `routers/{speak,transcribe,health}.py` are standalone REST endpoints.

## Gotchas

- `config.py` defaults `ollama_model` to `qwen3:8b`, but `.env.example` sets `llama3.1:8b`. The value in `.env` wins.
- `_reference/` is gitignored, private prototype code. Don't modify it, and don't treat it as part of the app.
- If `tools/check_files.py` reports a truncated file, restore its end from `git show HEAD:<path>`; don't just append a newline.

## Rules and what enforces them

When you are corrected for a mistake, fix it and add a row. A row enforced only by "this file" is a candidate for a real check; drop a row once its mistake can't happen.

| Rule | Past mistake | Enforced by |
|---|---|---|
| Files must not be committed cut off | `69ddb02`, `2465f5c` | `tools/check_files.py`: Claude Code hook on Edit/Write and `git commit` (`.claude/settings.json`), `dev.ps1 test`, CI |
| Every state field is declared in `AgentState` (LangGraph drops undeclared ones silently) | `d0de06b` → `deb55de` (`user_facts` dropped) | `pipeline.NODES` wrapper raises `UndeclaredStateKey`; `test_initial_state_sets_every_declared_field` |
| Parallel nodes writing the same field need a reducer | `a538944` (`node_timings`) | LangGraph raises `INVALID_CONCURRENT_GRAPH_UPDATE`; the integration tests run both nodes |
| No marker text or merged sentences reach the bubble or TTS | `c8f496a`, `5fb43c3` | `ReplyStreamer` is the only splitter; its tests feed every two-chunk split |
| Cancelled turns leave no work running | `8ed56f2`, `22be9aa` | `test_whisper_stt.py` cancel tests; barge-in tests in `test_ws_protocol.py` |
| The agent's own voice must not cut it off or become a learner turn | `6b41ebc` (600 ms echo guard), still interrupting itself on 2026-12-08 | `frontend/tests/turn-policy.test.js` (`EchoGate`) |
| No LLM retry after the first token (the client already showed and maybe spoke it) | `cc2dc67` | `test_ws_protocol.py` mid-stream failure test |
| Python 3.11+, local venv included (the stream writer needs 3.11 contextvars) | local 3.10 venv | `graph/runtime.py` refuses to import on 3.10 |
| Prompt/model changes come with before/after eval numbers | — | this file only (judgment call) |
| Commit to `master`, no branches unless asked | — | this file only (operator preference) |

## Conventions

- **Python:** 3.11 (Docker image and CI). `ruff` is the linter and formatter (`backend/ruff.toml`, line length 120); CI fails on `ruff check` or `ruff format --check`. Use built-in generics and `X | None`, not `Optional`.
- **Async:** no blocking calls inside `async def` (ruff `ASYNC` rules). CPU-bound or blocking work goes to an executor and must be cancellable (see Barge-in).
- **Tests are part of done:** a behaviour change comes with a test that fails without it; a bug fix comes with a regression test. `.\dev.ps1 test` must pass before committing.
- **Prompt / model changes:** run `evals.run_eval` before and after and put both headline numbers (recall, false-positive rate, correction accuracy, TTFT p50) in the commit message. Don't loosen `THRESHOLDS` to make a run pass without saying why.
- **Eval dataset:** add a case whenever a real conversation shows a wrong or missed correction. Labels must be unambiguous; the dataset tests reject a `fix` rule that the original mistake would pass.
- **Commits:** Conventional Commits (`feat(scope):`, `fix(scope):`, `test:`, `docs:`, `ci:`, `style:`).
