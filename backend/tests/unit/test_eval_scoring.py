"""
Unit tests for evals/scoring.py — the rules that grade the LLM.

If the grader is wrong, every eval number is wrong, so the grader gets tests too.
Also checks that the dataset itself is well-formed.
"""

import json
from pathlib import Path

import pytest

from evals.scoring import (
    check_thresholds,
    extract_correction,
    fix_is_correct,
    normalize,
    score_case,
    summarize,
)

ERROR_CASE = {"id": "t-1", "type": "tense", "input": "I goes to school yesterday.", "error": True,
              "fix": {"contains": ["went"], "not_contains": ["goes"]}}  # fmt: skip
OK_CASE = {"id": "ok-1", "type": "correct", "input": "I went to school yesterday.", "error": False}
GOOD_FEEDBACK = 'By the way, you could say: "I went to school yesterday."'


class TestNormalize:
    def test_case_quotes_and_punctuation(self):
        assert normalize("  Didn’t   GO, ok?! ") == "didn't go ok"


class TestExtractCorrection:
    def test_quoted_correction(self):
        assert extract_correction(GOOD_FEEDBACK) == "I went to school yesterday."

    def test_curly_quotes(self):
        assert extract_correction("By the way, you could say: “I went.”") == "I went."

    def test_falls_back_to_whole_text_when_format_is_wrong(self):
        assert extract_correction("Say 'I went' instead") == "Say 'I went' instead"


class TestFixIsCorrect:
    def test_all_contains_required(self):
        assert fix_is_correct("I went home", {"contains": ["went", "home"]})
        assert not fix_is_correct("I went out", {"contains": ["went", "home"]})

    def test_any_mode(self):
        assert fix_is_correct("I have been living here", {"contains": ["have lived", "have been living"], "any": True})

    def test_not_contains_catches_the_original_mistake(self):
        assert not fix_is_correct("I goes and went", {"contains": ["went"], "not_contains": ["goes"]})

    def test_matches_whole_words_only(self):
        # "went" must not match inside "wentworth"
        assert not fix_is_correct("I visited Wentworth", {"contains": ["went"]})

    def test_punctuation_does_not_matter(self):
        assert fix_is_correct("Although it was raining, we went.", {"not_contains": ["although it was raining, but"]})


class TestScoreCase:
    def test_correct_detection_and_fix_has_no_flags(self):
        assert score_case(ERROR_CASE, "Oh nice!", GOOD_FEEDBACK, 0.3, 1.0).flags == []

    def test_missed_error(self):
        assert "missed_error" in score_case(ERROR_CASE, "Oh nice!", None, 0.3, 1.0).flags

    def test_false_correction(self):
        assert "false_correction" in score_case(OK_CASE, "Nice!", GOOD_FEEDBACK, 0.3, 1.0).flags

    def test_wrong_fix(self):
        bad = 'By the way, you could say: "I goes to the school yesterday."'
        assert "wrong_fix" in score_case(ERROR_CASE, "Nice!", bad, 0.3, 1.0).flags

    def test_bad_format(self):
        assert "bad_format" in score_case(ERROR_CASE, "Nice!", "You should say 'I went'.", 0.3, 1.0).flags

    def test_leak_into_spoken_reply(self):
        reply = "Nice! By the way, you could say I went."
        assert "leak" in score_case(OK_CASE, reply, None, 0.3, 1.0).flags

    def test_too_long(self):
        assert "too_long" in score_case(OK_CASE, "word " * 41, None, 0.3, 1.0).flags


def _case(input_: str, error: bool = True) -> dict:
    return {"id": "x", "type": "t", "input": input_, "error": error, "fix": {}}


class TestParrot:
    """Real replies recorded on 2026-12-07/08 (evals/reports, gitignored), copied verbatim.
    gpt-oss-20b answered a third of all turns with the learner's sentence (or its
    correction) and every other gate still passed."""

    PARROTS = [
        # (learner, spoken reply, feedback or None) — all from openai/gpt-oss-20b
        ("She have two cats.", "She has two cats.", 'By the way, you could say: "She has two cats."'),
        ("Last weekend I watch a movie with my friends.", "I watched a movie with my friends last weekend.",
         'By the way, you could say: "Last weekend I watched a movie with my friends."'),
        ("I didn't went to work today.", "I didn’t go to work today.",
         "By the way, you could say: \"I didn't go to work today.\""),
        ("I live in Taipei since 2019.", "I’ve been living in Taipei since 2019.",
         'By the way, you could say: "I have lived in Taipei since 2019."'),
        ("Today is hotter than yesterday.", "Today is hotter than yesterday.", None),  # no error, still echoed
    ]  # fmt: skip
    ANSWERS = [
        # the same turns answered by gemini-3.5-flash-lite / qwen3.8-27b / gpt-oss-20b
        ("She have two cats.", "Two cats sound like a lot of fun! What are their names?"),
        ("One of my friend is a doctor.", "That's cool! What kind of doctor is your friend?"),
        ("I enjoy to swim in the ocean.", "Swimming in the ocean is so refreshing! Do you go to the beach often?"),
        ("I'm looking forward to see you.", "Sounds great! Looking forward to it too."),
        ("I have visited Japan last year.", "Sounds fun! What did you enjoy most in Japan?"),
        # qwen3.8-27b, 2026-12-10: reuses most of the learner's words, but asks them something
        ("I'm looking forward to meet you.", "I'm excited to meet you too! What are you most looking forward to?"),
    ]

    @pytest.mark.parametrize(("learner", "reply", "feedback"), PARROTS)
    def test_repeating_the_sentence_is_a_parrot(self, learner, reply, feedback):
        assert "parrot" in score_case(_case(learner, feedback is not None), reply, feedback, 0.3, 1.0).flags

    @pytest.mark.parametrize(("learner", "reply"), ANSWERS)
    def test_a_real_answer_is_not(self, learner, reply):
        assert "parrot" not in score_case(_case(learner), reply, GOOD_FEEDBACK, 0.3, 1.0).flags

    def test_echoing_a_correction_that_rewrote_most_words_is_a_parrot(self):
        # Not recorded: here the correction shares few words with the learner's sentence,
        # so only comparing with the correction catches the echo.
        feedback = 'By the way, you could say: "He and I went to the park."'
        r = score_case(_case("Me and him go to park."), "He and I went to the park.", feedback, 0.3, 1.0)
        assert "parrot" in r.flags

    def test_a_model_that_parrots_a_third_of_turns_fails_the_gate(self):
        learner, reply, feedback = self.PARROTS[0]
        parrots = [score_case(_case(learner), reply, feedback, 0.3, 1.0)] * 4
        answers = [score_case(_case(a), b, None, 0.3, 1.0) for a, b in self.ANSWERS] * 2
        m = summarize(parrots + answers)
        assert m["parrot_rate"] == round(len(parrots) / (len(parrots) + len(answers)), 4)
        assert any(f.startswith("parrot_rate") for f in check_thresholds(m))


class TestSummarize:
    def _results(self):
        return [
            score_case(ERROR_CASE, "Nice!", GOOD_FEEDBACK, 0.2, 1.0),  # TP, right fix
            score_case({**ERROR_CASE, "id": "t-2"}, "Nice!", None, 0.2, 1.0),  # FN
            score_case(OK_CASE, "Nice!", None, 0.2, 1.0),  # TN
            score_case({**OK_CASE, "id": "ok-2"}, "Nice!", GOOD_FEEDBACK, 0.2, 1.0),  # FP
        ]

    def test_confusion_and_rates(self):
        m = summarize(self._results())

        assert m["confusion"] == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
        assert m["precision"] == 0.5
        assert m["recall"] == 0.5
        assert m["f1"] == 0.5
        assert m["false_positive_rate"] == 0.5
        assert m["correction_accuracy"] == 1.0
        assert m["format_compliance"] == 1.0

    def test_failed_calls_are_excluded_and_counted(self):
        results = self._results()
        results[0].error = "TimeoutError"

        m = summarize(results)

        assert m["n_call_errors"] == 1
        assert m["confusion"]["tp"] == 0


class TestThresholds:
    def test_pass(self):
        assert (
            check_thresholds({"recall": 0.9, "leak_rate": 0.0}, {"recall": (">=", 0.7), "leak_rate": ("<=", 0)}) == []
        )

    def test_fail_lists_every_broken_gate(self):
        failures = check_thresholds({"recall": 0.5, "leak_rate": 0.1}, {"recall": (">=", 0.7), "leak_rate": ("<=", 0)})

        assert len(failures) == 2

    def test_not_applicable_metric_is_skipped(self):
        assert check_thresholds({"format_compliance": None}, {"format_compliance": (">=", 0.95)}) == []


class TestDataset:
    @pytest.fixture(scope="class")
    def cases(self):
        path = Path(__file__).resolve().parents[2] / "evals" / "grammar_cases.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def test_ids_are_unique(self, cases):
        ids = [c["id"] for c in cases]
        assert len(ids) == len(set(ids))

    def test_required_fields(self, cases):
        for c in cases:
            assert {"id", "input", "error", "type"} <= set(c), c["id"]
            assert isinstance(c["error"], bool), c["id"]

    def test_every_error_case_has_a_checkable_fix(self, cases):
        for c in cases:
            if c["error"]:
                assert c.get("fix", {}).get("contains") or c.get("fix", {}).get("not_contains"), c["id"]

    def test_the_mistake_itself_does_not_pass_its_own_fix_rule(self, cases):
        # If echoing the wrong sentence back counts as a correct fix, the rule is useless.
        for c in cases:
            if c["error"]:
                assert not fix_is_correct(c["input"], c["fix"]), c["id"]

    def test_both_classes_are_represented(self, cases):
        assert sum(c["error"] for c in cases) >= 20
        assert sum(not c["error"] for c in cases) >= 15

    def test_holdout_is_a_real_sample(self, cases):
        # Prompts are tuned on dev; holdout says whether the gain carries over to
        # sentences nobody tuned for, so it needs both classes and most error types.
        assert {c["split"] for c in cases} == {"dev", "holdout"}
        holdout = [c for c in cases if c["split"] == "holdout"]
        assert len(holdout) >= len(cases) // 4
        assert any(c["error"] for c in holdout) and any(not c["error"] for c in holdout)
        types = {c["type"] for c in cases if sum(d["type"] == c["type"] for d in cases) >= 3}
        assert types <= {c["type"] for c in holdout}


class TestMarkdownReport:
    def _report(self, results, passed):
        from evals.report_md import render_markdown

        meta = {
            "provider": "groq",
            "model": "m",
            "repeat": 1,
            "git_commit": "abc",
            "prompt_sha": "p",
            "dataset_sha": "d",
        }
        cases = [{**r.__dict__, "predicted_error": r.predicted_error} for r in results]
        return render_markdown({"meta": meta, "metrics": summarize(results), "passed": passed, "cases": cases})

    def test_shows_verdict_gates_and_flagged_cases(self):
        results = [
            score_case(ERROR_CASE, "Nice!", GOOD_FEEDBACK, 0.2, 1.0),
            score_case({**ERROR_CASE, "id": "t-2"}, "Nice!", None, 0.2, 1.0),
        ]

        md = self._report(results, passed=False)

        assert "❌ FAIL" in md
        assert "| Recall (errors caught) | 0.5 | >= 0.7 | ❌ |" in md
        assert "`t-2` | error not caught" in md

    def test_clean_run_has_no_flagged_table(self):
        md = self._report([score_case(OK_CASE, "Nice!", None, 0.2, 1.0)], passed=True)

        assert "✅ PASS" in md
        assert "None. 🎉" in md

    def test_pipes_in_model_output_do_not_break_the_table(self):
        bad = score_case(ERROR_CASE, "Nice!", "say | this", 0.2, 1.0)

        assert r"say \| this" in self._report([bad], passed=False)
