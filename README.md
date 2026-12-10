# Local Voice Agent: English Speaking Practice

A real-time voice partner for practising spoken English. You talk, it answers out loud within a couple of seconds, and if your sentence had a grammar mistake it shows a short correction next to the reply.

By default everything runs on your own machine in Docker: Whisper for speech-to-text, Ollama for the language model, Kokoro for the voice, Redis for memory. Each piece can also be switched to a cloud provider from the settings panel.

## Demo

https://github.com/user-attachments/assets/a39fec10-e798-4403-abb5-82050b18ce8c

## What it does

- **Hands-free conversation.** Voice activity detection runs in the browser. Speak, pause, and your turn is sent. No push-to-talk.
- **Fast replies.** Your words appear while you speak. The reply streams token by token, and the first sentence is spoken while the model is still writing the rest. Typical time from the end of your turn to the first audio is about 2 s (GPU Whisper, measured with `evals/latency_bench.py`).
- **Grammar correction that stays out of the way.** The model adds a one-line correction to the same reply. It appears in its own green bubble and is never read aloud. Fragments and speech-recognition errors are not "corrected".
- **Interrupt at any time.** Start talking while the agent speaks and it stops at once. Its own voice coming back through your speakers does not count as you.
- **Memory.** Within a session it remembers the recent turns plus older ones relevant to what you just said. Across sessions it remembers facts about you (name, job, goals, level, recurring mistakes).
- **Choose your providers.** Speech-to-text: local Whisper or OpenAI. Voice: local Kokoro or OpenAI. Language model: local Ollama, OpenAI, Groq, or **Free (auto)**, which uses free-tier Groq / Gemini / Mistral / Cerebras keys from `.env` and moves on to the next one when a provider hits its rate limit.
- **Works on a phone** through an ngrok HTTPS tunnel.

## Quick start

You need Docker Desktop and about 8 GB of free RAM (16 GB is more comfortable). Whisper is set up to use an NVIDIA GPU; see [Running without a GPU](#running-without-an-nvidia-gpu) if you don't have one.

```powershell
git clone https://github.com/sugarplumferry/local-voice-agent.git
cd local-voice-agent
copy .env.example .env          # cp on macOS / Linux
.\dev.ps1 up                    # or: docker compose up -d
docker exec voice-agent-ollama ollama pull llama3.1:8b   # first time only, ~4.7 GB
```

Open http://localhost:3000, click the microphone and start talking. The Whisper model (~240 MB for `small`) downloads on the first turn.

To skip the local LLM, set `GROQ_API_KEY` and/or `GEMINI_API_KEY` in `.env` (both have free tiers with no card), run `.\dev.ps1 restart`, and pick **Free (auto)** under ⚙ Settings.

### Running without an NVIDIA GPU

Delete the `deploy:` block under `backend` in `docker-compose.yml`. Whisper then runs on the CPU (about 1.8 s per turn for `small` instead of 0.3 s). Use `WHISPER_MODEL=base` or `tiny` if that is too slow.

## Using it

| Control | What it does |
|---|---|
| 🎙 | Start / stop listening |
| VU meter | Live mic level. Drag the red marker to set how loud counts as speech. |
| Silence slider | How long a pause ends your turn (300–1000 ms). Short is faster; longer lets you think mid-sentence. |
| Volume slider | Agent voice volume |
| ⚙ | Providers, API keys, model and voice |

Blue bubbles on the right are you, dark bubbles on the left are the agent, and green-bordered bubbles are grammar corrections.

API keys you type in ⚙ Settings are kept in your browser's localStorage and sent with each session. The server does not store them. Only the Free (auto) keys live on the server, in `.env`.

### On your phone

Mobile browsers only allow the microphone over HTTPS:

```powershell
winget install ngrok
ngrok config add-authtoken <your token>   # free at ngrok.com
.\dev.ps1 phone                           # containers + tunnel; open the https:// URL it prints
.\dev.ps1 phone-stop
```

> **The tunnel has no login.** Anyone with the URL can use your machine's model and your Free (auto) keys. Stop it when you are done. Without the tunnel, every port is bound to 127.0.0.1.

## Configuration (`.env`)

`.env.example` documents every setting. The ones you are most likely to change:

| Variable | Default | |
|---|---|---|
| `OLLAMA_MODEL` | `llama3.1:8b` | Any model you have pulled into Ollama |
| `LLM_FREE_CHAIN` | `groq,gemini,groq:qwen/qwen3.8-27b` | Order for Free (auto). `provider` or `provider:model`. Providers without a key are skipped; add `local` to end with Ollama. |
| `GROQ_API_KEY`, `GEMINI_API_KEY`, `MISTRAL_API_KEY`, `CEREBRAS_API_KEY` | empty | Keys for Free (auto); comma-separate several |
| `WHISPER_MODEL` | `small` | `tiny` / `base` / `small` / `medium` / `large-v3-turbo` |
| `WHISPER_LANGUAGE` | `en` | Fixing the language skips auto-detection |
| `TTS_VOICE` | `af_heart` | Kokoro voice ID |
| `LANGCHAIN_API_KEY` | empty | Turns on LangSmith tracing |

Run `.\dev.ps1 restart` after editing `.env`.

## How it works

```
Browser (mic + VAD) ──wss──► nginx :3000 ──/ws──► FastAPI   one LangGraph run per utterance

  transcribe ──(nothing said)──► end
      │
  load_context        Redis: recent + relevant turns, facts about the learner
      │
      ├──► llm_response   streams the reply; cuts it into sentences;
      │         │         holds back the "GRAMMAR:" correction
      │         ▼ sentences
      └──► tts            speaks each sentence while the LLM is still writing
                │
  save_turn           Redis history + background fact extraction
```

| Container | Role |
|---|---|
| `ollama` | Local LLM |
| `speaches` | Kokoro-82M text-to-speech (CPU) |
| `redis` | Conversation history and learner facts |
| `backend` | FastAPI + LangGraph + faster-whisper (GPU) |
| `frontend` | nginx: static files and the WebSocket proxy |

Memory details:
- **Per session:** up to 50 turns, kept 7 days. Each reply sees the last 4 turns plus up to 3 older ones that share keywords with what you said. Reloading the page starts a new session.
- **Per user:** up to 30 facts, kept 90 days, under an ID stored in your browser. Clear the site's storage to start fresh.

## Development

Day-to-day commands go through `.\dev.ps1 <command>` (`dev.bat` wraps it):

| Command | |
|---|---|
| `up` / `down` / `ps` / `logs` | Start, stop, status, follow backend logs |
| `restart` | After `.env` changes |
| `rebuild` | After `backend/requirements.txt` or the Dockerfile changes |
| `frontend` | After `frontend/nginx.conf` changes |
| `test` | Everything CI runs: file check, ruff, Python and JS tests with coverage. The stack doesn't need to be running. |
| `studio` | LangGraph Studio on :2024 (text in, tokens and correction out) |
| `review` | An LLM judge scores the last 24 h of real conversations in LangSmith |
| `phone` / `ngrok` (+ `-stop`) | Tunnel for mobile |

Backend Python and frontend files hot-reload; just save and refresh.

Quality is checked in three layers:
- **Unit and integration tests** (`backend/tests/`, `frontend/tests/`) run on every push. The integration tests drive the real WebSocket handler and graph, with only Whisper, TTS, the LLM and Redis faked.
- **Grammar eval** (`backend/evals/run_eval.py`): labelled learner sentences go through the real prompt and model. It reports recall, false-positive rate, correction accuracy, parrot rate (replies that only repeat the learner's sentence) and time to first token, and fails below set thresholds. Run it before and after any prompt or model change:
  ```powershell
  docker compose run --rm --no-deps backend python -m evals.run_eval                    # local Ollama
  docker compose run --rm --no-deps backend python -m evals.run_eval --provider free    # the Free (auto) chain
  ```
- **Latency benchmark** (`backend/evals/latency_bench.py`): replays fixed spoken sentences through the running stack and reports time to first audio.

[CLAUDE.md](CLAUDE.md) has the architecture notes, the WebSocket protocol pointers, the testing conventions and the rules each past bug produced.

## Project layout

```
backend/
  graph/        pipeline.py (the graph), nodes.py (prompt + nodes), reply_stream.py (sentence cutting,
                GRAMMAR marker), llm_router.py (Free (auto) fallback), facts.py, runtime.py, state.py
  routers/      ws.py (voice WebSocket, barge-in), chat.py (POST /chat, text in / SSE out), speak, transcribe, health
  services/     whisper_stt.py, speaches.py, openai_stt.py, openai_tts.py, ollama.py, redis_memory.py
  evals/        grammar eval, latency bench, LangSmith trace review
  tests/        unit/ and integration/
frontend/
  app.js        UI, WebSocket, audio playback
  turn-policy.js  echo vs. learner, turn continuation, stale messages (no DOM, unit-tested)
  vad-processor.js, audio-buffer.js, index.html, style.css, nginx.conf
tools/check_files.py   catches truncated files (hook + CI)
dev.ps1, dev.bat, docker-compose.yml, .env.example
```

## License

MIT
