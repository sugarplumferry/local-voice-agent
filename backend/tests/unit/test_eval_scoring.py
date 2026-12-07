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
