"""
Latency benchmark: the same spoken sentences through the real /ws handler.

Each sentence is synthesized once by Speaches (cached in evals/reports/bench_audio/),
then sent as one utterance over the real WebSocket handler with the real Whisper,
Speaches and LLM (the free chain by default). The server-side `timeline` of every
turn is collected: first_audio (learner stops talking → first audio) and its stages.

Usage (stack up: `dev.ps1 up`), from the repo root:
    docker compose run --rm --no-deps backend python -m evals.latency_bench --label before
    docker compose run --rm --no-deps backend python -m evals.latency_bench --label after \
        --compare evals/reports/latency_before.json

LangSmith tracing and fact extraction are off: bench turns are not conversations
and must not spend LLM quota on facts or show up in the trace review.
"""

import argparse
import asyncio
import json
import os
import sys
import uuid
from pathlib import Path

os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGSMITH_TRACING"] = "false"

HERE = Path(__file__).resolve().parent
REPORTS = HERE / "reports"
AUDIO_DIR = REPORTS / "bench_audio"

SENTENCES = [
    "Hi, how are you today?",
    "I go to the park yesterday with my friends.",
    "I am working as a software engineer for three years.",
    "What do you think about learning English with movies?",
    "She don't like coffee, so she drinks tea every morning.",
    "Last weekend I watched a really interesting documentary about the ocean.",
    "Can you give me some advice for my job interview next week?",
    "I have been to Japan two times and I want to go again.",
]


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--label", required=True, help="name of this run, e.g. cpu / gpu")
    p.add_argument("--rounds", type=int, default=2, help="times through all sentences (default 2)")
    p.add_argument("--llm", default="free", help="LLM setting as the browser sends it (default free)")
    p.add_argument("--compare", type=Path, help="earlier latency_<label>.json to compare against")
    return p.parse_args(argv)


async def ensure_audio() -> list[bytes]:
    from services.speaches import SpeachesService

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    tts = SpeachesService()
    out = []
    for i, text in enumerate(SENTENCES):
        path = AUDIO_DIR / f"{i:02d}.wav"
        if not path.exists():
            path.write_bytes(await tts.text_to_speech(text))
        out.append(path.read_bytes())
    return out


def run_turns(audio: list[bytes], rounds: int, llm: str) -> list[dict]:
    """One warm-up turn (model loading, connection setup), then the measured ones."""
    from fastapi.testclient import TestClient

    import graph.facts
    from main import app

    async def no_facts(*args, **kwargs):
        pass

    graph.facts.extract_and_store_facts = no_facts
    timelines = []
    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        session = f"bench-{uuid.uuid4().hex[:8]}"
        ws.send_json({"type": "init_session", "session_id": session, "user_id": session, "settings": {"llm": llm}})
        plan = [audio[0]] + audio * rounds
        for n, wav in enumerate(plan):
            ws.send_bytes(wav)
            while (msg := ws.receive_json())["type"] not in ("done", "error"):
                pass
            if msg["type"] == "error":
                print(f"\nturn {n}: error {msg['message']}", file=sys.stderr)
            elif n > 0:
                timelines.append(msg["timeline"])
            print("." if n else "w", end="", flush=True)
    print()
    return timelines


def summarize(timelines: list[dict]) -> dict:
    from evals.scoring import _pct
    from evals.trace_review import LATENCY_STAGES, latency_stages

    done = [t for t in timelines if "first_audio" in t]
    stages = [latency_stages(t) for t in done]
    first_audio = [t["first_audio"] for t in done]
    return {
        "n": len(done),
        "first_audio": {"p50": _pct(first_audio, 0.5), "p90": _pct(first_audio, 0.9)},
        "stages_p50": {
            label: _pct([s[i][1] for s in stages if s[i][1] is not None], 0.5)
            for i, (label, _, _) in enumerate(LATENCY_STAGES)
        },
    }


def print_summary(label: str, s: dict, base: dict | None) -> None:
    def row(name: str, now: float | None, before: float | None) -> str:
        line = f"  {name:<16}{now if now is not None else '-':>8}"
        if before and now is not None:
            line += f"{before:>10}  {(now - before) / before:+.0%}"
        return line

    print(f"\n{label}: {s['n']} turns" + (f"   (vs {base['label']}: {base['summary']['n']} turns)" if base else ""))
    b = base["summary"] if base else None
    print(row("first_audio p50", s["first_audio"]["p50"], b and b["first_audio"]["p50"]))
    print(row("first_audio p90", s["first_audio"]["p90"], b and b["first_audio"]["p90"]))
    for name, v in s["stages_p50"].items():
        print(row(name, v, b and b["stages_p50"].get(name)))


def main() -> int:
    args = parse_args()
    audio = asyncio.run(ensure_audio())
    print(f"{len(audio)} sentences x {args.rounds} rounds, llm={args.llm}")
    timelines = run_turns(audio, args.rounds, args.llm)
    s = summarize(timelines)
    base = json.loads(args.compare.read_text(encoding="utf-8")) if args.compare else None
    out = REPORTS / f"latency_{args.label}.json"
    out.write_text(json.dumps({"label": args.label, "summary": s, "timelines": timelines}, indent=2), encoding="utf-8")
    print_summary(args.label, s, base)
    print(f"Saved {out}")
    return 0 if s["n"] else 1


if __name__ == "__main__":
    sys.exit(main())
