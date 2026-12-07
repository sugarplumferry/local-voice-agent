"""
Review real conversations from LangSmith with an LLM judge.

Pulls the voice turns traced in the last N hours, has the judge model
(settings.judge_chain) score each new one, writes the scores back to LangSmith
as feedback on the trace (keys: judge, grammar_ok, input_clear, reply_quality,
first_audio_s) and writes one HTML page: latency first, then the turns worth a
look. See evals/trace_review.py for what is judged.

Usage (from backend/, needs LANGCHAIN_API_KEY and the judge's API keys):
    python -m evals.review_traces                  # last 24 h
    python -m evals.review_traces --hours 168      # last week
    python -m evals.review_traces --rejudge        # judge again even if already judged
    python -m evals.review_traces --no-feedback    # don't write scores to LangSmith
    python -m evals.review_traces --calibrate evals/reports/<eval report>.json
        # judge the labelled eval cases and compare with the rule-based scoring:
        # how far can the judge be trusted?

Turns already judged are not judged again; their verdict is read back from the
`judge` feedback, so the page always covers the whole window.
"""

import argparse
import asyncio
import json
import logging
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

# The judge's own LLM calls must not show up as conversations in the project.
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGSMITH_TRACING"] = "false"

HERE = Path(__file__).resolve().parent
REPORTS_DIR = HERE / "reports"
RATE_LIMIT_RETRIES = 4


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hours", type=float, default=24, help="look back this many hours (default 24)")
    p.add_argument("--limit", type=int, default=300, help="max turns to fetch")
    p.add_argument("--rejudge", action="store_true", help="judge turns that already have a verdict again")
    p.add_argument("--no-feedback", action="store_true", help="don't write scores back to LangSmith")
    # Groq's free gpt-oss-120b allows 8000 tokens/min (~8 judge calls); beyond that the chain falls back.
    p.add_argument("--rpm", type=float, default=10, help="max judge requests per minute")
    p.add_argument("--calibrate", type=Path, help="eval report JSON: judge its cases and compare with the rules")
    p.add_argument("--out", type=Path, help="report path without extension (default evals/reports/review_<time>)")
    return p.parse_args(argv)


def build_judge():
    from config import settings
    from graph.llm_router import FallbackChatModel
    from graph.nodes import free_chain_candidates

    candidates = free_chain_candidates(temperature=0, num_predict=None, streaming=False, chain=settings.judge_chain)
    if not candidates:
        sys.exit(f"No API key for any judge in JUDGE_CHAIN={settings.judge_chain!r}")
    return FallbackChatModel(candidates=candidates), settings.judge_chain


async def judge_turns(turns: list, judge, rpm: float) -> None:
    """Fills turn.verdict (or turn.judge_error) for each turn, in place."""
    from evals.run_eval import Throttle
    from evals.trace_review import judge_messages, parse_verdict
    from graph.llm_router import is_rate_limit, retry_after_seconds

    throttle = Throttle(rpm)
    sem = asyncio.Semaphore(2)

    async def one(turn) -> None:
        async with sem:
            last: Exception | None = None
            for attempt in range(RATE_LIMIT_RETRIES + 2):
                await throttle.wait()
                try:
                    msg = await judge.ainvoke(judge_messages(turn))
                    turn.verdict = parse_verdict(str(msg.content))
                    print(".", end="", flush=True)
                    return
                except ValueError as exc:  # unparseable answer: ask once more
                    last = exc
                    if attempt >= 1:
                        break
                except Exception as exc:  # noqa: BLE001 — recorded on the turn
                    last = exc
                    if not is_rate_limit(exc) or attempt >= RATE_LIMIT_RETRIES:
                        break
                    print("~", end="", flush=True)
                    await asyncio.sleep(min((retry_after_seconds(exc) or 15.0) + 1.0, 65.0))
            turn.judge_error = f"{type(last).__name__}: {last}"
            print("x", end="", flush=True)

    await asyncio.gather(*(one(t) for t in turns))
    print()


def write_report(out: Path, turns: list, summary: dict, meta: dict) -> Path:
    from evals.trace_review import render_html, report_json

    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(
        json.dumps(report_json(turns, summary, meta), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    page = out.with_suffix(".html")
    page.write_text(render_html(turns, summary, meta), encoding="utf-8")
    return page


# Fields turn_from_run reads, plus what the trace link needs (PROJECT_ID, TRACE_ID).
# The query returns only these; anything left out comes back as None.
RUN_FIELDS = ["ID", "NAME", "STATUS", "START_TIME", "INPUTS", "OUTPUTS", "ERROR", "PROJECT_ID", "TRACE_ID"]
_url_slots = asyncio.Semaphore(5)


async def _run_url(client, run) -> str | None:
    """Link to the trace in the LangSmith UI; a missing link is not worth failing over."""
    async with _url_slots:
        try:
            response = await client.runs.get_url(
                run.id, project_id=run.project_id, trace_id=run.trace_id, start_time=run.start_time.isoformat()
            )
            return response.url
        except Exception:  # noqa: BLE001
            return None


async def review(args: argparse.Namespace) -> int:
    from langsmith import Client

    from config import settings
    from evals.trace_review import (
        FEEDBACK_KEYS,
        TURN_RUN_NAMES,
        feedback_items,
        summarize,
        turn_from_run,
        verdict_from_feedback,
    )

    if not settings.langchain_api_key:
        sys.exit("LANGCHAIN_API_KEY is not set")
    client = Client(api_key=settings.langchain_api_key)
    project = settings.langchain_project
    project_id = str((await client.aread_project(project_name=project)).id)
    since = datetime.now(UTC) - timedelta(hours=args.hours)
    # SmithDB query (client.runs.query): async paginator, newest first, only the
    # `selects` fields come back. min_start_time must be given (default: last 24 h).
    runs = []
    async for run in client.runs.query(
        project_ids=[project_id],
        is_root=True,
        min_start_time=since,
        filter="or(" + ", ".join(f'eq(name, "{n}")' for n in TURN_RUN_NAMES) + ")",
        selects=RUN_FIELDS,
        page_size=min(args.limit, 1000),
    ):
        runs.append(run)
        if len(runs) >= args.limit:
            break
    turns = [turn_from_run(r) for r in runs]
    urls = await asyncio.gather(*(_run_url(client, run) for run in runs))
    for turn, url in zip(turns, urls, strict=True):
        turn.url = url
    print(f"{len(turns)} turns in '{project}' since {since:%Y-%m-%d %H:%M} UTC")

    by_id = {t.run_id: t for t in turns}
    old_feedback = list(client.list_feedback(run_ids=list(by_id), feedback_key=list(FEEDBACK_KEYS))) if turns else []
    if not args.rejudge:
        for fb in old_feedback:
            turn = by_id.get(str(fb.run_id))
            if fb.key == "judge" and turn and not turn.verdict:
                turn.verdict = verdict_from_feedback(fb.value)

    todo = [t for t in turns if t.judgeable and not t.verdict]
    judge, judge_name = build_judge()
    if todo:
        print(f"Judging {len(todo)} new turns with {judge_name} ...", flush=True)
        await judge_turns(todo, judge, args.rpm)
        if not args.no_feedback:
            judged = {t.run_id for t in todo if t.verdict}
            for fb in old_feedback:  # --rejudge: replace, don't pile up a second set of scores
                if str(fb.run_id) in judged:
                    client.delete_feedback(fb.id)
            for turn in todo:
                for item in feedback_items(turn):
                    client.create_feedback(
                        turn.run_id,
                        session_id=project_id,  # required since the SmithDB migration
                        feedback_source_type="model",
                        source_info={"judge": judge_name},
                        **item,
                    )
            print(f"Scores written to LangSmith ({sum(bool(t.verdict) for t in todo)} turns).")

    summary = summarize(turns)
    meta = {
        "project": project,
        "range": f"{since.astimezone():%Y-%m-%d %H:%M} 起 {args.hours:g} 小時",
        "judge": judge_name,
        "generated": f"{datetime.now().astimezone():%Y-%m-%d %H:%M}",
    }
    out = args.out or REPORTS_DIR / f"review_{datetime.now():%Y%m%d-%H%M%S}"
    page = write_report(out, turns, summary, meta)

    fa = summary["first_audio"]
    print(
        f"\nFirst audio p50 {fa['p50'] or '-'}s p95 {fa['p95'] or '-'}s ({fa['n']} turns with a timeline) | "
        f"problems {summary['n_problems']}/{summary['n_judged']} | unclear input {summary['n_unclear']} | "
        f"failed {summary['n_failed']}"
    )
    print(f"Report: {page}")
    return 0


# Rule-based flags (evals/scoring.py) → the grammar verdict the judge should give.
RULE_TO_VERDICT = {"missed_error": "missed_error", "false_correction": "false_correction", "wrong_fix": "wrong_fix"}


async def calibrate(args: argparse.Namespace) -> int:
    """Judge the labelled eval cases and compare with the rule-based result."""
    from evals.trace_review import Turn

    report = json.loads(args.calibrate.read_text(encoding="utf-8"))
    cases = [c for c in report["cases"] if not c.get("error")]
    turns = [
        Turn(
            run_id=c["id"],
            started="",
            status="success",
            transcript=c["input"],
            reply=c["reply"],
            feedback=c["feedback"],
        )
        for c in cases
    ]
    judge, judge_name = build_judge()
    print(f"Calibrating {judge_name} on {len(turns)} labelled cases from {args.calibrate.name} ...", flush=True)
    await judge_turns(turns, judge, args.rpm)

    agree, rows, unclear = 0, [], 0
    for c, t in zip(cases, turns, strict=True):
        expected = next((RULE_TO_VERDICT[f] for f in c["flags"] if f in RULE_TO_VERDICT), "ok")
        got = t.verdict["grammar"] if t.verdict else "judge_error"
        unclear += bool(t.verdict and t.verdict["input"] == "unclear")
        if got == expected:
            agree += 1
        else:
            rows.append((c["id"], expected, got, c["input"], c["feedback"], (t.verdict or {}).get("comment")))
    print(f"\nJudge agrees with the rules on {agree}/{len(cases)} cases ({agree / len(cases):.0%}).")
    print(f"Inputs judged 'unclear' (all eval inputs are complete sentences, so ideally 0): {unclear}")
    for cid, exp, got, inp, fb, comment in rows:
        print(f"  {cid:<11} rules={exp:<16} judge={got:<17} {inp!r} -> {fb!r}  [{comment}]")
    return 0


if __name__ == "__main__":
    # A 429 just moves the judge to the next model; the chain's warning per switch is noise here.
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("graph.llm_router").setLevel(logging.ERROR)
    a = parse_args()
    sys.exit(asyncio.run(calibrate(a) if a.calibrate else review(a)))
