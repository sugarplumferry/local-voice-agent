"""
Scoring for the grammar-feedback eval. Pure functions only (no LLM calls), so the
scoring itself is unit-tested in tests/unit/test_eval_scoring.py.

Every metric here is computed by rule against labels in grammar_cases.jsonl; no
model is asked for its opinion. That makes two runs with the same model outputs
always score the same.
"""

import re
import statistics
from collections import Counter
from dataclasses import asdict, dataclass, field

# The format SYSTEM_PROMPT asks for:  By the way, you could say: "<corrected>"
FEEDBACK_FORMAT = re.compile(r'^By the way, you could say: "(?P<fix>[^"]+)"\s*$')
LEAK_PATTERNS = ("grammar:", "you could say")

# A spoken reply longer than this is tiring to listen to.
MAX_SPOKEN_WORDS = 40

# The spoken reply must answer the learner, not hand their sentence back. A reply that
# asks nothing and where less than this share of words is new (not in the learner's
# sentence or the correction) is a "parrot". Recorded replies (2026-12-07..10): every
# parrot was <= 0.43 new ("She has two cats." for "She have two cats."), every answer
# without a question >= 0.55. A question carries the talk on even when it reuses the
# learner's words: "I'm excited to meet you too! What are you most looking forward to?"
MIN_NEW_WORD_SHARE = 0.5

# Quality gates. run_eval exits non-zero when any of these fails, so the eval
# can block a prompt or model change. Tune them after recording a baseline.
THRESHOLDS = {
    "recall": (">=", 0.70),  # share of real errors that got a correction
    "false_positive_rate": ("<=", 0.15),  # share of correct sentences wrongly "corrected"
    "correction_accuracy": (">=", 0.70),  # detected errors whose correction is actually right
    "format_compliance": (">=", 0.95),  # corrections that follow the exact format
    "leak_rate": ("<=", 0.0),  # replies where correction text leaked into the spoken part
    # replies that only repeat the learner's sentence or its correction. Added after
    # gpt-oss-20b did it in 1 of 3 turns and still passed every other gate.
    "parrot_rate": ("<=", 0.05),
}


def normalize(text: str) -> str:
    """Lowercase, unify quotes/apostrophes, drop punctuation except apostrophes,
    collapse spaces. Applied to both model output and expected fragments."""
    text = text.lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"[^\w\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_correction(feedback: str) -> str:
    """The corrected sentence inside the quotes, or the whole feedback when the
    model ignored the format (format_compliance already penalises that)."""
    m = FEEDBACK_FORMAT.match(feedback.strip().replace("“", '"').replace("”", '"'))
    return m.group("fix") if m else feedback


def fix_is_correct(correction: str, fix: dict) -> bool:
    """Check a correction against the case's `fix` rule.

    contains:     fragments that must appear (all of them, or one if "any": true)
    not_contains: fragments that must not appear (the original mistake)"""
    text = f" {normalize(correction)} "
    wanted = [f" {normalize(f)} " for f in fix.get("contains", [])]
    banned = [f" {normalize(f)} " for f in fix.get("not_contains", [])]
    if wanted:
        hits = [w in text for w in wanted]
        if not (any(hits) if fix.get("any") else all(hits)):
            return False
    return not any(b in text for b in banned)


def new_word_share(reply: str, learner: str, correction: str | None) -> float | None:
    """Share of the reply's words that are in neither the learner's sentence nor the correction."""
    words = normalize(reply).split()
    if not words:
        return None
    known = set(normalize(learner).split()) | set(normalize(correction or "").split())
    return sum(w not in known for w in words) / len(words)


@dataclass
class CaseResult:
    id: str
    type: str
    input: str
    expected_error: bool
    reply: str
    feedback: str | None
    ttft_s: float | None
    total_s: float
    error: str | None = None  # exception text when the call itself failed
    llm_used: str | None = None  # which candidate answered (free fallback chain only)
    flags: list[str] = field(default_factory=list)

    @property
    def predicted_error(self) -> bool:
        return self.feedback is not None


def score_case(case: dict, reply: str, feedback: str | None, ttft_s: float | None, total_s: float) -> CaseResult:
    r = CaseResult(
        id=case["id"],
        type=case["type"],
        input=case["input"],
        expected_error=case["error"],
        reply=reply,
        feedback=feedback,
        ttft_s=ttft_s,
        total_s=total_s,
    )
    if r.expected_error and not r.predicted_error:
        r.flags.append("missed_error")
    if not r.expected_error and r.predicted_error:
        r.flags.append("false_correction")
    if r.feedback is not None:
        if not FEEDBACK_FORMAT.match(r.feedback.replace("“", '"').replace("”", '"')):
            r.flags.append("bad_format")
        if r.expected_error and not fix_is_correct(extract_correction(r.feedback), case.get("fix", {})):
            r.flags.append("wrong_fix")
    if any(p in reply.lower() for p in LEAK_PATTERNS):
        r.flags.append("leak")
    share = new_word_share(reply, r.input, extract_correction(r.feedback) if r.feedback else None)
    if share is not None and share < MIN_NEW_WORD_SHARE and "?" not in reply:
        r.flags.append("parrot")
    if not reply.strip():
        r.flags.append("empty_reply")
    if len(reply.split()) > MAX_SPOKEN_WORDS:
        r.flags.append("too_long")
    return r


def _ratio(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    idx = min(len(values) - 1, max(0, round(q * (len(values) - 1))))
    return round(values[idx], 3)


def summarize(results: list[CaseResult]) -> dict:
    ok = [r for r in results if r.error is None]
    tp = sum(r.expected_error and r.predicted_error for r in ok)
    fp = sum(not r.expected_error and r.predicted_error for r in ok)
    fn = sum(r.expected_error and not r.predicted_error for r in ok)
    tn = sum(not r.expected_error and not r.predicted_error for r in ok)
    precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    f1 = round(2 * precision * recall / (precision + recall), 4) if precision and recall else 0.0
    with_feedback = [r for r in ok if r.predicted_error]
    words = [len(r.reply.split()) for r in ok]

    by_type: dict[str, dict] = {}
    for t in sorted({r.type for r in ok}):
        rows = [r for r in ok if r.type == t]
        flagged = sum(("missed_error" in r.flags) or ("false_correction" in r.flags) for r in rows)
        by_type[t] = {"n": len(rows), "detection_accuracy": _ratio(len(rows) - flagged, len(rows))}

    return {
        "n_cases": len(results),
        "n_call_errors": len(results) - len(ok),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": _ratio(fp, fp + tn),
        "correction_accuracy": _ratio(sum(r.expected_error and "wrong_fix" not in r.flags for r in with_feedback), tp),
        "format_compliance": _ratio(sum("bad_format" not in r.flags for r in with_feedback), len(with_feedback)),
        "leak_rate": _ratio(sum("leak" in r.flags for r in ok), len(ok)),
        "parrot_rate": _ratio(sum("parrot" in r.flags for r in ok), len(ok)),
        "empty_reply_rate": _ratio(sum("empty_reply" in r.flags for r in ok), len(ok)),
        "reply_words": {
            "mean": round(statistics.mean(words), 1) if words else None,
            "p95": _pct(words, 0.95),
            f"share_over_{MAX_SPOKEN_WORDS}": _ratio(sum("too_long" in r.flags for r in ok), len(ok)),
        },
        "latency_s": {
            "ttft_p50": _pct([r.ttft_s for r in ok if r.ttft_s is not None], 0.5),
            "ttft_p95": _pct([r.ttft_s for r in ok if r.ttft_s is not None], 0.95),
            "total_p50": _pct([r.total_s for r in ok], 0.5),
            "total_p95": _pct([r.total_s for r in ok], 0.95),
        },
        "by_type": by_type,
        "answered_by": dict(Counter(r.llm_used for r in ok if r.llm_used)),
    }


def check_thresholds(metrics: dict, thresholds: dict = THRESHOLDS) -> list[str]:
    """Return a human-readable line for every failed gate (empty list = pass)."""
    failures = []
    for name, (op, limit) in thresholds.items():
        value = metrics.get(name)
        if value is None:
            continue  # metric not applicable (e.g. no corrections at all → no format score)
        if (op == ">=" and value < limit) or (op == "<=" and value > limit):
            failures.append(f"{name} = {value} (needs {op} {limit})")
    if metrics.get("n_call_errors"):
        failures.append(f"{metrics['n_call_errors']} LLM calls failed")
    return failures


def result_to_dict(r: CaseResult) -> dict:
    return {**asdict(r), "predicted_error": r.predicted_error}
