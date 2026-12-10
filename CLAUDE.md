# CLAUDE.md

Local, real-time voice English-practice agent: browser mic → FastAPI WebSocket → faster-whisper STT → LangGraph/LLM (one call writes the reply and the grammar correction) → sentence-level TTS → browser playback. Everything runs in Docker Compose. `.\dev.ps1 help` lists the dev commands; `.\dev.ps1 test` runs everything CI runs.

## Working here

- Commit straight to `master`; branch only when asked (operator preference).
- From Claude Code's bash `!` prompt, run `powershell -ExecutionPolicy Bypass -File dev.ps1 <cmd>`. Bash expands `$` inside double quotes, so PowerShell code passed through `powershell -Command "…"` arrives mangled.
- `.\dev.ps1 phone` puts the app on the internet with no auth: anyone with the URL uses the local model and the free-tier keys. Stop the tunnel when done.
- A behaviour change comes with a test that fails without it.
- Speed changes: measure `first_audio` with `evals/latency_bench.py` before and after.

## Not visible in the code

- Barge-in cancels the whole graph run, so every await in a node must survive cancellation. Cancelling an asyncio task does not stop work running in a thread: an executor-based service has to stop on a `threading.Event` set in its `finally` (see `whisper_stt.transcribe_streaming`). Without it every barge-in left a Whisper job running and the UI stuck on "transcribing".
- API keys typed in the browser are never stored on the server; only the free-tier chain's keys live in `.env`.
