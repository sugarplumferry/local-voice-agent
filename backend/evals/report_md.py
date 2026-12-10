"""
Render an eval report (the dict run_eval writes as JSON) as Markdown.

Used for the GitHub Actions job summary (shown on the run page, no download
needed) and saved next to every local JSON report.
"""

from evals.scoring import THRESHOLDS

METRIC_LABELS = {
    "recall": "Recall (errors caught)",
    "false_positive_rate": "False-positive rate (correct sentences 'corrected')",
    "correction_accuracy": "Correction accuracy",
    "format_compliance": "Format compliance",
    "leak_rate": "Leak rate (correction spoken aloud)",
    "parrot_rate": "Parrot rate (reply only repeats the sentence)",
}

FLAG_HELP = {
    "missed_error": "error not caught",
    "false_correction": "correct sentence was 'corrected'",
    "wrong_fix": "correction is wrong",
    "bad_format": "correction not in the required format",
    "leak": "correction leaked into the spoken reply",
    "parrot": "reply only repeats the learner's sentence or the correction",
    "too_long": "spoken reply too long",
    "empty_reply": "empty reply",
}


def _fmt(value) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".") if value else "0"
    return str(value)


def _cell(text: str | None, limit: int = 90) -> str:
    text = (text or "").replace("\n", " ").replace("|", "\\|").strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _gate_ok(value, op: str, limit: float) -> bool:
    return value is None or (value >= limit if op == ">=" else value <= limit)


def render_markdown(report: dict) -> str:
    meta, m = report["meta"], report["metrics"]
    c, lat, words = m["confusion"], m["latency_s"], m["reply_words"]
    verdict = "✅ PASS" if report["passed"] else "❌ FAIL"
    lines = [
        f"## Grammar eval: {verdict}",
        "",
        f"**{meta['provider']}:{meta['model']}** · {m['n_cases']} cases · repeat {meta['repeat']} · "
        f"commit `{meta.get('git_commit') or '?'}` · prompt `{meta['prompt_sha']}` · dataset `{meta['dataset_sha']}`",
        "",
        "### Quality gates",
        "",
        "| Metric | Value | Gate | |",
        "|---|---:|---:|:-:|",
    ]
    for name, (op, limit) in THRESHOLDS.items():
        value = m.get(name)
        mark = "✅" if _gate_ok(value, op, limit) else "❌"
        lines.append(f"| {METRIC_LABELS.get(name, name)} | {_fmt(value)} | {op} {_fmt(limit)} | {mark} |")
    if m.get("n_call_errors"):
        lines.append(f"| LLM calls that failed | {m['n_call_errors']} | 0 | ❌ |")

    lines += [
        "",
        "### Details",
        "",
        "| | |",
        "|---|---|",
        f"| Precision / F1 | {_fmt(m['precision'])} / {_fmt(m['f1'])} |",
        f"| Confusion | TP {c['tp']} · FP {c['fp']} · FN {c['fn']} · TN {c['tn']} |",
        f"| Time to first token | p50 {_fmt(lat['ttft_p50'])}s · p95 {_fmt(lat['ttft_p95'])}s |",
        f"| Total time | p50 {_fmt(lat['total_p50'])}s · p95 {_fmt(lat['total_p95'])}s |",
        f"| Spoken reply | mean {_fmt(words['mean'])} words · p95 {_fmt(words['p95'])} |",
    ]
    if m.get("answered_by"):
        lines.append("| Answered by | " + " · ".join(f"{k} {v}" for k, v in m["answered_by"].items()) + " |")

    weak = {t: v for t, v in m["by_type"].items() if (v["detection_accuracy"] or 0) < 1}
    if weak:
        lines += [
            "",
            "### Detection accuracy below 100% by error type",
            "",
            "| Type | Accuracy | Cases |",
            "|---|---:|---:|",
        ]
        lines += [f"| {t} | {_fmt(v['detection_accuracy'])} | {v['n']} |" for t, v in sorted(weak.items())]

    flagged = [r for r in report["cases"] if r["flags"] or r["error"]]
    lines += ["", f"### Flagged cases ({len(flagged)})", ""]
    if flagged:
        lines += ["| Case | Problem | Learner said | Model's correction |", "|---|---|---|---|"]
        for r in flagged:
            problem = "call failed" if r["error"] else ", ".join(FLAG_HELP.get(f, f) for f in r["flags"])
            shown = r["error"] or r["feedback"] or "(none)"
            lines.append(f"| `{r['id']}` | {_cell(problem, 60)} | {_cell(r['input'])} | {_cell(shown)} |")
    else:
        lines.append("None. 🎉")
    return "\n".join(lines) + "\n"
