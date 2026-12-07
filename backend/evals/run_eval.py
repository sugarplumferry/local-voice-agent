"""
Grammar-feedback eval: runs every case in grammar_cases.jsonl through the REAL
production code path (graph.nodes.llm_response_node: same prompt, same parsing,
same retries) against a real LLM, then scores the answers by rule.

Usage (from backend/):
    python -m evals.run_eval                                   # local Ollama, model from OLLAMA_MODEL
    python -m evals.run_eval --model llama3.1:8b
    python -m evals.run_eval --provider groq --model openai/gpt-oss-20b    # needs GROQ_API_KEY
    python -m evals.run_eval --provider openai --model gpt-4o-mini         # needs OPENAI_API_KEY
    python -m evals.run_eval --provider cerebras                           # needs CEREBRAS_API_KEY
    python -m evals.run_eval --provider gemini                             # needs GEMINI_API_KEY
    python -m evals.run_eval --provider free     # the production fallback chain (all keys that are set)
    python -m evals.run_eval --repeat 3 --only tense,agree

Free tiers allow ~30 requests/min, so cloud runs are throttled (--rpm) and a 429
is waited out (the provider's "try again in Xs") instead of failing the case.

A JSON report is written to evals/reports/. Exit code 1 = a quality gate failed.
"""

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES_FILE = HERE / "grammar_cases.jsonl"
REPORTS_DIR = HERE / "reports"
CLOUD_PROVIDERS = ["groq", "cerebras", "gemini", "mistral", "openai"]
RATE_LIMIT_RETRIES = 6


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--provider", choices=["local", *CLOUD_PROVIDERS, "free"], default="local")
    p.add_argument("--model", help="model name (local: Ollama tag; default from OLLAMA_MODEL / provider default)")
    p.add_argument("--repeat", type=int, default=1, help="run each case N times (the reply uses temperature 0.7)")
    p.add_argument("--concurrency", type=int, help="parallel calls (default: 1 local, 2 cloud)")
    p.add_argument("--rpm", type=float, help="max requests per minute (default: none local, 20 cloud, 60 free)")
    p.add_argument("--only", help="comma-separated id prefixes, e.g. 'tense,ok'")
    p.add_argument("--out", type=Path, help="report path (default: evals/reports/<time>_<model>.json)")
    return p.parse_args(argv)


def load_cases(only: str | None) -> list[dict]:
    cases = [json.loads(line) for line in CASES_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    if only:
        prefixes = tuple(p.strip() for p in only.split(","))
        cases = [c for c in cases if c["id"].startswith(prefixes)]
    return cases


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=HERE)
        return out.stdout.strip() or None
    except OSError:
        return None


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


async def main(args: argparse.Namespace) -> int:
    # settings is built at import time, so the local model override must be set first.
    if args.provider == "local" and args.model:
        os.environ["OLLAMA_MODEL"] = args.model

    from langchain_core.callbacks import AsyncCallbackHandler

    from config import settings
    from evals.report_md import render_markdown
    from evals.scoring import THRESHOLDS, check_thresholds, result_to_dict, score_case, summarize
    from graph.llm_router import is_rate_limit, retry_after_seconds
    from graph.nodes import SYSTEM_PROMPT, llm_response_node

    configurable: dict = {}
    model = settings.ollama_model
    if args.provider in CLOUD_PROVIDERS:
        env = f"{args.provider.upper()}_API_KEY"
        keys = [k.strip() for k in os.environ.get(env, "").split(",") if k.strip()]
        if not keys:
            sys.exit(f"{env} is not set")
        model = args.model or getattr(settings, f"{args.provider}_model", None) or "gpt-4o-mini"
        configurable = {"llm_provider": args.provider, f"{args.provider}_api_key": keys[0], "llm_model": model}
    elif args.provider == "free":
        configurable = {"llm_provider": "free"}
        model = settings.llm_free_chain

    cases = load_cases(args.only) * args.repeat
    concurrency = args.concurrency or (1 if args.provider == "local" else 2)
    rpm = args.rpm or {"local": None, "free": 60}.get(args.provider, 20)
    sem = asyncio.Semaphore(concurrency)
    throttle = Throttle(rpm)
    print(
        f"Running {len(cases)} cases on {args.provider}:{model} (concurrency {concurrency}, rpm {rpm})...", flush=True
    )

    class FirstToken(AsyncCallbackHandler):
        """Records when the first streamed token arrives (time to first token)."""

        def __init__(self) -> None:
            self.at: float | None = None

        async def on_llm_new_token(self, token: str, **kwargs) -> None:
            if self.at is None and token:
                self.at = time.perf_counter()

    async def run_case(case: dict):
        state = {
            "messages": [],
            "current_input": case["input"],
            "grammar_error": False,
            "feedback_text": None,
            "response_text": None,
            "node_timings": {},
            "session_id": "eval",
            "audio_output": None,
            "skip_tts": True,
            "user_facts": [],
        }
        first = FirstToken()
        config = {
            "configurable": configurable,
            "callbacks": [first],
            "run_name": f"eval:{case['id']}",
            "metadata": {"eval": True, "case_id": case["id"]},
        }
        async with sem:
            for attempt in range(RATE_LIMIT_RETRIES + 1):
                await throttle.wait()
                first.at = None
                start = time.perf_counter()
                try:
                    out = await llm_response_node(state, config)
                    break
                except Exception as exc:  # noqa: BLE001 — recorded in the report
                    if is_rate_limit(exc) and attempt < RATE_LIMIT_RETRIES:
                        # A rate limit says nothing about quality: wait it out, don't score it.
                        wait = min((retry_after_seconds(exc) or 15.0) + 1.0, 65.0)
                        print("~", end="", flush=True)
                        await asyncio.sleep(wait)
                        continue
                    r = score_case(case, "", None, None, time.perf_counter() - start)
                    r.error = f"{type(exc).__name__}: {exc}"
                    return r
            total = time.perf_counter() - start
        ttft = round(first.at - start, 3) if first.at else None
        r = score_case(case, out["response_text"] or "", out["feedback_text"], ttft, round(total, 3))
        r.llm_used = out.get("llm_used")
        mark = "x" if r.flags or r.error else "."
        print(mark, end="", flush=True)
        return r

    results = await asyncio.gather(*(run_case(c) for c in cases))
    print()

    metrics = summarize(results)
    failures = check_thresholds(metrics)
    report = {
        "meta": {
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            "provider": args.provider,
            "model": model,
            "repeat": args.repeat,
            "git_commit": git_commit(),
            "dataset_sha": sha(CASES_FILE.read_text(encoding="utf-8")),
            "prompt_sha": sha(SYSTEM_PROMPT),
        },
        "metrics": metrics,
        "thresholds": {k: f"{op} {v}" for k, (op, v) in THRESHOLDS.items()},
        "passed": not failures,
        "failed_gates": failures,
        "cases": [result_to_dict(r) for r in results],
    }

    out = (
        args.out
        or REPORTS_DIR
        / f"{datetime.now():%Y%m%d-%H%M%S}_{args.provider}_{model.replace('/', '-').replace(':', '-')}.json"
    )
    write_reports(report, out, render_markdown(report))

    print_summary(report)
    print(f"\nReport: {out} (+ .md)")
    return 0 if not failures else 1


def write_reports(report: dict, out: Path, markdown: str) -> None:
    """JSON + Markdown next to it; on GitHub Actions also the job summary,
    which shows on the run page with no artifact download needed."""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out.with_suffix(".md").write_text(markdown, encoding="utf-8")
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as f:
            f.write(markdown)


class Throttle:
    """Spaces request starts at least 60/rpm seconds apart (None = unlimited)."""

    def __init__(self, rpm: float | None) -> None:
        self.interval = 60.0 / rpm if rpm else 0.0
        self.next_at = 0.0
        self.lock = asyncio.Lock()

    async def wait(self) -> None:
        if not self.interval:
            return
        async with self.lock:
            now = time.monotonic()
            if self.next_at > now:
                await asyncio.sleep(self.next_at - now)
            self.next_at = max(now, self.next_at) + self.interval


def print_summary(report: dict) -> None:
    m = report["metrics"]
    c = m["confusion"]
    print(f"\n== {report['meta']['provider']}:{report['meta']['model']}  (prompt {report['meta']['prompt_sha']}) ==")
    print(f"Detection   precision {m['precision']}  recall {m['recall']}  F1 {m['f1']}  FPR {m['false_positive_rate']}")
    print(f"            TP {c['tp']}  FP {c['fp']}  FN {c['fn']}  TN {c['tn']}")
    print(f"Correction  accuracy {m['correction_accuracy']}  format {m['format_compliance']}  leak {m['leak_rate']}")
    w, lat = m["reply_words"], m["latency_s"]
    print(f"Reply       mean {w['mean']} words, p95 {w['p95']}")
    print(f"Latency     TTFT p50 {lat['ttft_p50']}s p95 {lat['ttft_p95']}s", end=" | ")
    print(f"total p50 {lat['total_p50']}s p95 {lat['total_p95']}s")
    if m.get("answered_by"):
        print("Answered by " + "  ".join(f"{k} {v}" for k, v in m["answered_by"].items()))
    print("By type     " + "  ".join(f"{t} {v['detection_accuracy']}" for t, v in m["by_type"].items()))

    flagged = [r for r in report["cases"] if r["flags"] or r["error"]]
    if flagged:
        print(f"\nFlagged cases ({len(flagged)}):")
        for r in flagged[:25]:
            detail = r["error"] or (r["feedback"] or "(no correction)")
            print(f"  {r['id']:<11} {','.join(r['flags']) or 'error':<26} {r['input']!r} -> {detail[:80]!r}")
    print("\nGates: " + ("PASS" if report["passed"] else "FAIL\n  " + "\n  ".join(report["failed_gates"])))


if __name__ == "__main__":
    sys.exit(asyncio.run(main(parse_args())))
