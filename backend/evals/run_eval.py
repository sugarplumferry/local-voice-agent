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
    python -m evals.run_eval --provider free     # EVERY model in LLM_FREE_CHAIN, one after another
    python -m evals.run_eval --repeat 3 --only tense,agree

--provider free gates each chain entry on its own. Production falls back to any of
them when the one before is rate-limited, so each one answers learners; running the
chain as a whole only measured whichever model came first (a model further down,
gpt-oss-20b, echoed the correction as its reply and nobody noticed).

Free tiers allow ~30 requests/min, so cloud runs are throttled (--rpm) and a 429
is waited out (the provider's "try again in Xs") instead of failing the case.

A JSON report per model is written to evals/reports/. Exit code 1 = a quality gate
failed for any model.
"""

import argparse
import asyncio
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
    p.add_argument(
        "--split",
        choices=["dev", "holdout", "all"],
        default="all",
        help="tune a prompt on dev; look at holdout only once at the end, or it stops measuring "
        "anything you did not tune for",
    )
    p.add_argument("--out", type=Path, help="report path (default: evals/reports/<time>_<model>.json)")
    p.add_argument(
        "--record",
        action="store_true",
        help="add each model that passes every gate to evals/passed_models.json and remove each that fails "
        "(the app refuses to start with an LLM_FREE_CHAIN model not in it); the eval workflow sets this",
    )
    return p.parse_args(argv)


def load_cases(only: str | None, split: str = "all") -> list[dict]:
    cases = [json.loads(line) for line in CASES_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    if split != "all":
        cases = [c for c in cases if c["split"] == split]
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
    from evals.passed_models import text_sha  # the startup check compares against the same sha

    return text_sha(text)


def first_key(raw: str | None) -> str | None:
    keys = [k.strip() for k in (raw or "").split(",") if k.strip()]
    return keys[0] if keys else None


def chain_targets(chain: str, keys: dict[str, str | None], default_models: dict[str, str]) -> tuple[list, list]:
    """(provider, model) for every LLM_FREE_CHAIN entry that has a key, and the entries
    skipped for lack of one (production skips them too). A "local" entry is Ollama."""
    targets, skipped = [], []
    for entry in (e.strip() for e in chain.split(",") if e.strip()):
        provider, _, model = entry.partition(":")
        if provider == "local":
            targets.append(("local", model or default_models["local"]))
        elif keys.get(provider):
            targets.append((provider, model or default_models.get(provider, "")))
        else:
            skipped.append(entry)
    return targets, skipped


def report_path(out: Path | None, provider: str, model: str, several: bool) -> Path:
    slug = f"{provider}_{model.replace('/', '-').replace(':', '-')}"
    if out is None:
        return REPORTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_{slug}.json"
    return out.with_name(f"{out.stem}_{slug}{out.suffix}") if several else out


async def main(args: argparse.Namespace) -> int:
    # settings is built at import time, so the local model override must be set first.
    if args.provider == "local" and args.model:
        os.environ["OLLAMA_MODEL"] = args.model
    if args.record and (args.only or args.split != "all"):
        sys.exit("--record needs the full dataset: drop --only / --split")

    from config import settings

    defaults = {"local": settings.ollama_model}
    defaults |= {p: getattr(settings, f"{p}_model", "") for p in CLOUD_PROVIDERS if hasattr(settings, f"{p}_model")}
    if args.provider == "free":
        keys = {p: first_key(getattr(settings, f"{p}_api_key", None)) for p in CLOUD_PROVIDERS}
        targets, skipped = chain_targets(settings.llm_free_chain, keys, defaults)
        if skipped:
            print(f"Skipped (no API key, so production skips them too): {', '.join(skipped)}")
        if not targets:
            sys.exit("--provider free: no LLM_FREE_CHAIN entry has an API key")
    elif args.provider == "local":
        targets = [("local", settings.ollama_model)]
    else:
        targets = [(args.provider, args.model or defaults.get(args.provider) or "gpt-4o-mini")]

    failed = []
    for provider, model in targets:
        out = report_path(args.out, provider, model, several=len(targets) > 1)
        if not await run_target(args, provider, model, out):
            failed.append(f"{provider}:{model}")
    if len(targets) > 1:
        print("\n== Chain: " + ("every model passed" if not failed else "FAILED: " + ", ".join(failed)))
    return 1 if failed else 0


async def run_target(args: argparse.Namespace, provider: str, model: str, out: Path) -> bool:
    """Run the dataset against one provider/model, write its report; True if every gate passed."""
    from langchain_core.callbacks import AsyncCallbackHandler

    from config import settings
    from evals.report_md import render_markdown
    from evals.scoring import THRESHOLDS, check_thresholds, result_to_dict, score_case, summarize
    from graph.llm_router import is_rate_limit, retry_after_seconds
    from graph.nodes import SYSTEM_PROMPT, llm_response_node
    from graph.state import new_turn_state

    configurable: dict = {}
    if provider != "local":
        env = f"{provider.upper()}_API_KEY"
        key = first_key(os.environ.get(env) or getattr(settings, f"{provider}_api_key", None))
        if not key:
            sys.exit(f"{env} is not set")
        configurable = {"llm_provider": provider, f"{provider}_api_key": key, "llm_model": model}

    cases = load_cases(args.only, args.split) * args.repeat
    concurrency = args.concurrency or (1 if provider == "local" else 2)
    rpm = args.rpm or (None if provider == "local" else 20)
    sem = asyncio.Semaphore(concurrency)
    throttle = Throttle(rpm)
    print(f"Running {len(cases)} cases on {provider}:{model} (concurrency {concurrency}, rpm {rpm})...", flush=True)

    class FirstToken(AsyncCallbackHandler):
        """Records when the first streamed token arrives (time to first token)."""

        def __init__(self) -> None:
            self.at: float | None = None

        async def on_llm_new_token(self, token: str, **kwargs) -> None:
            if self.at is None and token:
                self.at = time.perf_counter()

    async def run_case(case: dict):
        state = new_turn_state("eval", "eval", current_input=case["input"])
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
            "provider": provider,
            "model": model,
            "repeat": args.repeat,
            "split": args.split,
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

    write_reports(report, out, render_markdown(report))
    if args.record:
        from evals.passed_models import record

        run_url = None
        if os.environ.get("GITHUB_RUN_ID"):
            run_url = (
                f"{os.environ.get('GITHUB_SERVER_URL', 'https://github.com')}/"
                f"{os.environ.get('GITHUB_REPOSITORY', '')}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
            )
        meta = {k: report["meta"][k] for k in ("time", "git_commit", "dataset_sha", "prompt_sha", "repeat")}
        meta |= {"cases": len(results), "run": run_url}
        record(provider, model, not failures, meta)

    print_summary(report)
    print(f"\nReport: {out} (+ .md)")
    return not failures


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
