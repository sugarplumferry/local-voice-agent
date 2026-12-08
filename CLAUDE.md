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
| `.\dev.ps1 review` | LLM judge over the last 24 h of real conversations in LangSmith; writes scores back, opens the HTML report |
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
- Fakes sit only at the system boundary (`FakeSTT`, `FakeTTS`, `ScriptedLLM` built on LangChain's `GenericFakeChatModel`, fakeredis). Don't mock our own functions; test what the client sees (WS messages in/out) so tests survive refactors. The move of ws.py logic into the graph passed `test_ws_protocol.py` with its assertions unchanged. Node unit tests pass a LangGraph `Runtime` whose `stream_writer` records messages (`turn_with()` in `test_llm_node.py`).
- `FakeSTT` treats the audio bytes as the transcript; `b"<silence>"`, `b"<error>"` and `b"slow:<text>"` are control inputs. In a `ScriptedLLM` reply, `<pause>` stops the stream for 1 s (to see what reaches the client while the model is still writing); `FakeTTS` takes `<slow-tts>` and `<tts-fail>`.
- Eval scoring is rule-based (`evals/scoring.py`): precision / recall / false-positive rate of grammar detection, correction accuracy against `fix` rules in `grammar_cases.jsonl`, format compliance, leak rate, reply length, TTFT and total latency. `THRESHOLDS` are the quality gates (exit code 1 on failure). Reports go to `evals/reports/` (gitignored) and record `prompt_sha` / `dataset_sha` so runs are comparable.
- **Trace review** (`evals/review_traces.py` CLI, logic in `evals/trace_review.py`): reviews real turns, not the clean eval sentences. It reads `voice_turn` root runs from LangSmith, and a judge (`JUDGE_CHAIN`, a bigger model than the one answering) labels each one: input `clear` / `unclear` (a fragment, a Whisper mishearing or hallucination, which must not be corrected), grammar `ok` / `missed_error` / `false_correction` / `wrong_fix` / `corrected_unclear`, and a reply score from 1 to 5. Scores go back to the trace as feedback (`judge` holds the whole verdict, so already-judged turns are read back instead of judged again). Latency comes from `timeline` (below). `--calibrate <eval report>` judges the labelled cases and compares against the rules; it agreed on 57/60 with gpt-oss-120b, leaning lenient. When it flags a real mistake, add the case to `grammar_cases.jsonl`; when it flags a Whisper hallucination, add the phrase to `_HALLUCINATION_PHRASES`.
- **Turn timeline:** `TurnIO.mark()` records seconds since the audio reached the server (`stt_done`, `transcript`, `context_loaded`, `llm_first_token`, `first_sentence`, `first_audio`, `llm_done`, `tts_done`). `save_turn_node` copies it into state, so it is traced, and `done` carries it to the client. `first_audio` is the headline latency; the browser's VAD silence window (Silence slider) comes before it and is not included.
- Coverage (`backend/.coveragerc`, branch coverage, `run_eval.py` and tests excluded) runs in CI and `dev.ps1 test`; CI fails below `fail_under` (85%, currently ~90%) and posts the per-file table to the run summary. Use the report to find untested risky paths, not to chase 100%: thin HTTP wrappers (`speaches.py`, `ollama.py`) and Whisper model loading are intentionally low.
- `frontend/` has no build step and no tests; CI runs `node --check` on every JS file.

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
2. **`load_context_node`**: `RedisMemory.get_relevant_messages` (last 4 turns + up to 3 keyword-relevant older turns) and the facts in `user:<user_id>:facts`.
3. **`llm_response_node`** streams the reply through `ReplyStreamer` (`graph/reply_stream.py`): it sends `token` messages, puts each finished sentence on `TurnIO.sentences`, and at the end sends `feedback`. Its `finally` always puts `None` on the queue, so `tts_node` cannot hang when the LLM fails.
4. **`tts_node`** runs **in parallel** with the LLM node. It turns queued sentences into `audio` messages (base64 WAV) in order, so speech starts while the model is still writing. A failed sentence is skipped.
5. **`save_turn_node`**: `add_turn` to Redis, then a fire-and-forget `graph/facts.py` task: one LLM call extracts JSON facts, then one LLM dedup call per fact returns ADD / SKIP / REPLACE:N.

**How nodes reach the client: LangGraph's run context and stream writer (`graph/runtime.py`).** The caller builds one `TurnIO` per turn and runs `pipeline.astream(state, config, context=turn, stream_mode=["custom", "values"])` (the graph declares `context_schema=TurnIO`). `TurnIO` holds the audio bytes, the STT/TTS services, the sentence queue and the per-connection `session` dict (`user_speaking`, `last_feedback`, updated by the websocket loop while the graph runs). Nodes take `runtime: Runtime[TurnIO] | None = None`, get both with `turn_io(runtime)`, and write protocol-shaped dicts (`{"type": "token", ...}`) with `runtime.stream_writer`; `ws.py` forwards each `custom` chunk as-is, adding only `stop_playback`, `error` and `done`.
- Audio and services stay out of `AgentState` on purpose: state is traced, and raw audio must never go to LangSmith. LangGraph leaves objects and keys containing `key`/`token`/`secret` out of trace metadata.
- **Python 3.11+ is required, including the local venv.** In async nodes the stream writer needs contextvars that only 3.11 propagates; on 3.10 it fails with "Called get_config outside of a runnable context". `graph/runtime.py` refuses to import on 3.10 so the failure is obvious.
- Without a context (Studio) STT/TTS are skipped but `token` / `feedback` still stream, so Studio shows them live. A direct node call (the eval) passes no runtime and nothing is written. Studio runs in text-in mode: give `current_input`, `session_id`, `user_id`.

### Grammar correction is a marker in the single LLM reply

There is no separate grammar node. `SYSTEM_PROMPT` in `graph/nodes.py` tells the model to append `\nGRAMMAR: …`; `GRAMMAR_MARKER` lives in `graph/reply_stream.py`.
- `ReplyStreamer` keeps back the last `len(GRAMMAR_MARKER)-1` streamed chars until the next chunk shows whether they start a marker, so no part of the marker or the correction reaches the chat bubble or TTS. Its tests feed every two-chunk split of a reply.
- `nodes.split_grammar_feedback` splits the final text into `response_text` and `feedback_text` (the eval uses the same function). `llm_response_node` suppresses a correction identical to the previous one on the same connection.

If you change the marker or the prompt format, update both, then run the eval and compare against the previous report.

### Providers are chosen per connection

The client sends `init_session {session_id, user_id, settings}`. `_build_providers` then picks:
- **STT:** `whisper_service` (local) or `OpenAISTTService`.
- **TTS:** `SpeachesService` or `OpenAITTSService`.
- **LLM config:** the choice is passed through LangGraph `configurable` (`llm_provider`, keys, `llm_model`). `nodes._get_llm` reads it and builds ChatOllama, ChatOpenAI or ChatGroq.

API keys come from the browser's localStorage and are never stored on the server, **except** the free-tier chain (`llm_provider="free"`, "Free (auto)" in the UI), whose keys live in `.env` (`GROQ_API_KEY`, `GEMINI_API_KEY`, `MISTRAL_API_KEY`, `CEREBRAS_API_KEY`, comma-separated for several keys; order in `LLM_FREE_CHAIN`). Any new STT/TTS service must implement `transcribe_streaming(bytes, language=)` or `text_to_speech(text) -> bytes`.

### Free-tier fallback chain (`graph/llm_router.py`)

`FallbackChatModel` is a normal LangChain chat model wrapping one candidate per key. `LLM_FREE_CHAIN` entries are `provider` or `provider:model`; free-tier limits are per model, so a second model of the same provider is a separate quota. Several keys from one account share the account's limits, so they don't add quota. Before the first token, any failure moves to the next candidate; a 429 also puts that candidate on cooldown for the time the provider asked for ("try again in 2s", `retry-after`, Gemini `retryDelay`; default 30s), 401/402/403/404 for 10 min (bad key, no plan, model retired). After the first token, errors are raised (never splice two providers' replies). Cooldowns live in the module-level `COOLDOWNS`, shared across instances, because `_get_llm` builds a new chain per call. Each attempt is a child run with metadata `llm_candidate`, so LangSmith shows which provider failed and which answered. `llm_response_node` iterates the outer model's `astream`, so it sees each token once; anything that listens to callback events instead (`astream_events`) would see every token twice, because the outer model re-emits the inner one's. Cerebras, Gemini and Mistral go through `ChatOpenAI` with their OpenAI-compatible `base_url`.

### Barge-in

When a new binary utterance arrives while a task is still running, ws.py:
1. sends `stop_playback`,
2. cancels the task and awaits it,
3. starts the new one.

Cancelling the task cancels the graph run, and LangGraph cancels the running nodes (both parallel ones included). LLM retry (`_classify_llm_error`) treats `CancelledError` as `hard`, so it is never retried. Keep new awaits cancellation-safe, and never catch `BaseException` in a node without re-raising `CancelledError`.

LLM retry happens only **before the first token**. After that the client has already shown and maybe spoken part of the reply, so a retry would replay it from the start; the error is raised instead.

**Cancelling an asyncio task does not stop work running in a thread.** Whisper runs on a single-worker executor; `transcribe_streaming` sets a `threading.Event` in its `finally` so an abandoned job stops between segments. Without it, each barge-in left a job running and the UI got stuck on "transcribing" behind the backlog. Any new executor-based service needs the same pattern (covered by `tests/unit/test_whisper_stt.py`).

### State / identity

- `SESSION_ID` is a new UUID on every page load and scopes `session:<id>:messages`: 50 turns, 7-day TTL.
- `USER_ID` is persisted in localStorage (`voice_agent_user_id`) and scopes long-term facts: 30 max, 90-day TTL.
- Any new field passed into the graph **must be declared in `graph/state.py` `AgentState`**, or LangGraph silently drops it (this lost `user_facts` once). Now enforced: nodes are registered through `pipeline.NODES`, whose wrapper raises `UndeclaredStateKey` for an undeclared returned key, and a test requires `new_turn_state()` to set exactly the declared fields. Build initial state with `new_turn_state()`. Non-serializable per-turn things (audio, services, queues, callbacks) go in `TurnIO`, not state.

### WebSocket protocol

The protocol is documented in the `ws.py` module docstring. The frontend handles it in the `switch (msg.type)` in `frontend/app.js`. VAD runs in an AudioWorklet (`vad-processor.js`) and is configured through `port.postMessage({type:"config", …})`. `audio-buffer.js` encodes the WAV that is sent as one binary frame per utterance. The voice UI only uses `/ws`. `routers/chat.py` (`POST /chat`) runs the same graph in text-in mode and turns the streamed messages into SSE events; `routers/{speak,transcribe,health}.py` are standalone REST endpoints.

## Gotchas

- **Files have been silently truncated before** (`69ddb02`, `2465f5c`: `nodes.py`, `ws.py`, `redis_memory.py`, `app.js`; two of them still compiled). `tools/check_files.py` now catches it: a text file not ending in a newline, a Python or JS syntax error. It runs as a Claude Code hook after every Edit/Write and before every `git commit` (`.claude/settings.json`), in `dev.ps1 test` and in CI. If it fires, restore the file's end from `git show HEAD:<path>`; don't just append a newline.
- `config.py` defaults `ollama_model` to `qwen3:8b`, but `.env.example` sets `llama3.1:8b`. The value in `.env` wins.
- `_reference/` is gitignored, private prototype code. Don't modify it, and don't treat it as part of the app.

## Rules and what enforces them

When you are corrected for a mistake, fix it and add a row. A row enforced only by "this file" is a candidate for a real check; drop a row once its mistake can't happen.

| Rule | Past mistake | Enforced by |
|---|---|---|
| Files must not be committed cut off | `69ddb02`, `2465f5c` | `tools/check_files.py`: Claude Code hook on Edit/Write and `git commit`, `dev.ps1 test`, CI |
| Every state field is declared in `AgentState` | `d0de06b` → `deb55de` (`user_facts` dropped) | `pipeline.NODES` wrapper raises `UndeclaredStateKey`; `test_initial_state_sets_every_declared_field` |
| Parallel nodes writing the same field need a reducer | `a538944` (`node_timings`) | LangGraph raises `INVALID_CONCURRENT_GRAPH_UPDATE`; the integration tests run both nodes |
| No marker text or merged sentences reach the bubble or TTS | `c8f496a`, `5fb43c3` | `ReplyStreamer` is the only splitter; its tests feed every two-chunk split |
| Cancelled turns leave no work running | `8ed56f2`, `22be9aa` | `test_whisper_stt.py` cancel tests; barge-in tests in `test_ws_protocol.py` |
| No LLM retry after the first token | `cc2dc67` | `test_ws_protocol.py` mid-stream failure test |
| Python 3.11+ for the stream writer | local 3.10 venv | `graph/runtime.py` refuses to import on 3.10 |
| Prompt/model changes come with before/after eval numbers | — | this file only (judgment call) |
| Commit to `master`, no branches unless asked | — | this file only (operator preference) |

## Conventions

- **Python:** 3.11 (Docker image and CI). `ruff` is the linter and formatter (`backend/ruff.toml`, line length 120); CI fails on `ruff check` or `ruff format --check`. Use built-in generics and `X | None`, not `Optional`.
- **Async:** no blocking calls inside `async def` (ruff `ASYNC` rules). CPU-bound or blocking work goes to an executor and must be cancellable (see Barge-in).
- **Tests are part of done:** a behaviour change comes with a test that fails without it; a bug fix comes with a regression test. `.\dev.ps1 test` must pass before committing.
- **Prompt / model changes:** run `evals.run_eval` before and after and put both headline numbers (recall, false-positive rate, correction accuracy, TTFT p50) in the commit message. Don't loosen `THRESHOLDS` to make a run pass without saying why.
- **Eval dataset:** add a case whenever a real conversation shows a wrong or missed correction. Labels must be unambiguous; the dataset tests reject a `fix` rule that the original mistake would pass.
- **Commits:** Conventional Commits (`feat(scope):`, `fix(scope):`, `test:`, `docs:`, `ci:`, `style:`). Commit to `master` directly; no feature branches unless asked.
