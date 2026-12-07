"""The trace review logic: reading LangSmith runs, parsing the judge's verdict,
the feedback written back, latency stages and the HTML page."""

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from evals.trace_review import (
    Turn,
    feedback_items,
    is_problem,
    judge_messages,
    latency_stages,
    needs_attention,
    parse_verdict,
    render_html,
    summarize,
    turn_from_run,
    verdict_from_feedback,
)

GOOD = {
    "input": "clear",
    "input_reason": None,
    "likely_meant": None,
    "grammar": "ok",
    "expected_correction": None,
    "reply_score": 5,
    "reply_issue": None,
    "comment": "沒問題",
}

TIMELINE = {
    "stt_done": 0.4,
    "transcript": 0.4,
    "context_loaded": 0.45,
    "llm_first_token": 0.8,
    "first_sentence": 1.0,
    "first_audio": 1.3,
    "llm_done": 1.6,
    "tts_done": 2.2,
}


def verdict(**kw) -> dict:
    return {**GOOD, **kw}


def run(**kw) -> SimpleNamespace:
    base = {
        "id": "run-1",
        "start_time": datetime(2026, 12, 7, 10, 45, tzinfo=UTC),
        "status": "success",
        "inputs": {},
        "outputs": {},
        "error": None,
    }
    return SimpleNamespace(**{**base, **kw})


class TestTurnFromRun:
    def test_voice_turn_has_the_transcript_in_its_outputs(self):
        t = turn_from_run(
            run(
                inputs={"current_input": ""},
                outputs={
                    "current_input": " and software engineering. ",
                    "response_text": "Nice!",
                    "feedback_text": None,
                    "messages": [{"role": "user", "content": "Hi"}],
                    "llm_used": "gemini:gemini-3.5-flash-lite",
                    "timeline": TIMELINE,
                },
            )
        )
        assert t.transcript == "and software engineering."
        assert t.history == [{"role": "user", "content": "Hi"}]
        assert t.timeline["first_audio"] == 1.3
        assert t.judgeable

    def test_older_runs_had_it_in_the_inputs(self):
        t = turn_from_run(run(inputs={"current_input": "I go there."}, outputs={"response_text": "Cool."}))
        assert t.transcript == "I go there."
        assert t.timeline == {}

    def test_a_barge_in_is_not_a_failure(self):
        t = turn_from_run(run(status="error", error="CancelledError()Traceback ...", outputs=None))
        assert t.status == "cancelled"
        assert not t.judgeable and not needs_attention(t)
        assert summarize([t])["n_failed"] == 0

    @pytest.mark.parametrize(
        ("status", "error", "expected"),
        [
            ("SUCCESS", None, "success"),  # SmithDB client.runs.query returns uppercase
            ("ERROR", "RuntimeError: boom", "error"),
            ("ERROR", "CancelledError()", "cancelled"),
            ("CANCELLED", None, "cancelled"),
            ("INTERRUPTED", None, "cancelled"),
            ("PENDING", None, "pending"),
        ],
    )
    def test_smithdb_statuses(self, status, error, expected):
        t = turn_from_run(run(status=status, error=error, outputs={"current_input": "Hi.", "response_text": "Hello!"}))
        assert t.status == expected
        assert t.judgeable == (expected == "success")

    def test_failed_and_empty_runs_are_not_judged(self):
        assert not turn_from_run(run(status="error", error="boom", outputs=None)).judgeable
        assert not turn_from_run(run(outputs={"current_input": "", "response_text": "Hi"})).judgeable


class TestJudgeMessages:
    def test_history_transcript_reply_and_correction_reach_the_judge(self):
        turn = Turn(
            "r",
            "",
            "success",
            transcript="I go there yesterday.",
            reply="Oh nice!",
            feedback='By the way, you could say: "I went there yesterday."',
            history=[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
        )
        body = judge_messages(turn)[-1].content
        assert "Learner: Hi\nCoach: Hello!" in body
        assert '"I go there yesterday."' in body
        assert "I went there yesterday." in body

    def test_first_turn_without_correction(self):
        body = judge_messages(Turn("r", "", "success", transcript="Hi.", reply="Hello!"))[-1].content
        assert "first turn" in body
        assert "correction shown to the learner: (none)" in body

    def test_only_recent_history_is_sent(self):
        history = [{"role": "user", "content": f"msg {i}"} for i in range(20)]
        body = judge_messages(Turn("r", "", "success", transcript="x", reply="y", history=history))[-1].content
        assert "msg 19" in body and "msg 13" not in body


class TestParseVerdict:
    def test_json_inside_a_code_fence(self):
        text = '```json\n{"input": "Unclear", "grammar": "corrected_unclear", "reply_score": "2/5",'
        text += ' "likely_meant": "I study software engineering.", "comment": "null"}\n```'
        v = parse_verdict(text)
        assert v["input"] == "unclear"
        assert v["grammar"] == "corrected_unclear"
        assert v["reply_score"] == 2
        assert v["likely_meant"] == "I study software engineering."
        assert v["comment"] is None

    def test_score_is_clamped(self):
        assert parse_verdict('{"input": "clear", "grammar": "ok", "reply_score": 9}')["reply_score"] == 5

    @pytest.mark.parametrize(
        "text",
        [
            "I think it's fine.",
            "{not json}",
            '{"input": "maybe", "grammar": "ok", "reply_score": 3}',
            '{"input": "clear", "grammar": "great", "reply_score": 3}',
            '{"input": "clear", "grammar": "ok", "reply_score": "high"}',
        ],
    )
    def test_unusable_answers_raise(self, text):
        with pytest.raises(ValueError):
            parse_verdict(text)


class TestFeedback:
    def test_a_problem_turn(self):
        turn = Turn(
            "r",
            "",
            "success",
            "and software engineering.",
            timeline=TIMELINE,
            verdict=verdict(input="unclear", grammar="corrected_unclear", likely_meant="I study SE.", reply_score=3),
        )
        items = {i["key"]: i for i in feedback_items(turn)}
        assert items["judge"]["score"] == 0
        assert items["grammar_ok"] == {"key": "grammar_ok", "score": 0, "value": "corrected_unclear", "comment": None}
        assert items["input_clear"]["comment"] == "I study SE."
        assert items["reply_quality"]["score"] == 0.6
        assert items["first_audio_s"]["score"] == 1.3

    def test_no_latency_score_without_a_timeline_and_nothing_without_a_verdict(self):
        assert "first_audio_s" not in {i["key"] for i in feedback_items(Turn("r", "", "success", "x", verdict=GOOD))}
        assert feedback_items(Turn("r", "", "success", "x")) == []

    def test_the_stored_verdict_reads_back(self):
        stored = feedback_items(Turn("r", "", "success", "x", verdict=verdict(grammar="wrong_fix")))[0]["value"]
        assert verdict_from_feedback(stored) == verdict(grammar="wrong_fix")
        assert verdict_from_feedback("ok") is None
        assert verdict_from_feedback({"input": "?"}) is None

    def test_what_counts_as_a_problem(self):
        assert not is_problem(GOOD)
        assert is_problem(verdict(grammar="missed_error"))
        assert is_problem(verdict(reply_score=2))
        assert needs_attention(Turn("r", "", "success", "x", verdict=verdict(input="unclear")))
        assert needs_attention(Turn("r", "", "error", "x"))
        assert not needs_attention(Turn("r", "", "success", "x", verdict=GOOD))


class TestLatency:
    def test_stages_add_up_to_first_audio(self):
        stages = dict(latency_stages(TIMELINE))
        assert stages == {
            "語音辨識": 0.4,
            "等你說完": 0.0,
            "讀取記憶": 0.05,
            "LLM 寫出第一句": 0.55,
            "TTS 合成第一句": 0.3,
        }
        assert sum(stages.values()) == pytest.approx(TIMELINE["first_audio"])

    def test_missing_milestones(self):
        stages = dict(latency_stages({"first_sentence": 0.5}))  # text-in mode, TTS failed
        assert stages["語音辨識"] is None and stages["TTS 合成第一句"] is None

    def test_summary(self):
        turns = [
            Turn("a", "", "success", "x", timeline=TIMELINE, verdict=GOOD, llm_used="gemini"),
            Turn("b", "", "success", "x", timeline={**TIMELINE, "first_audio": 3.0}, verdict=verdict(input="unclear")),
            Turn("c", "", "success", "x", verdict=verdict(grammar="missed_error", reply_score=4)),
            Turn("d", "", "error", ""),
        ]
        s = summarize(turns)
        assert (s["n_turns"], s["n_judged"], s["n_failed"], s["n_problems"], s["n_unclear"]) == (4, 3, 1, 1, 1)
        assert s["first_audio"] == {"n": 2, "p50": 1.3, "p95": 3.0, "max": 3.0}
        assert s["stage_means"]["語音辨識"] == 0.4
        assert s["grammar"] == {"ok": 2, "missed_error": 1}
        assert s["answered_by"] == {"gemini": 1}

    def test_empty_summary(self):
        s = summarize([])
        assert s["first_audio"]["p50"] is None and s["reply_score_mean"] is None


class TestHtml:
    def page(self, turns):
        return render_html(turns, summarize(turns), {"range": "24h", "judge": "groq", "generated": "now"})

    def test_headline_latency_and_the_turns_worth_a_look(self):
        unclear = Turn(
            "r1",
            "2026-12-07T10:45:00",
            "success",
            "and software engineering.",
            reply="Great field!",
            feedback='By the way, you could say: "Help me with software engineering."',
            timeline=TIMELINE,
            url="https://smith.langchain.com/r1",
            verdict=verdict(input="unclear", grammar="corrected_unclear", likely_meant="I study SE.", comment="切段"),
        )
        fine = Turn("r2", "2026-12-07T10:46:00", "success", "I like jazz.", reply="Me too!", verdict=GOOD)
        page = self.page([unclear, fine])
        assert "說完 → 第一聲" in page and "1.30s" in page
        assert "沒說清楚 / 可能聽錯" in page and "I study SE." in page and "切段" in page
        assert "https://smith.langchain.com/r1" in page
        assert page.count('class="turn"') == 1  # only the unclear one is in the "look at these" list

    def test_text_is_escaped(self):
        page = self.page([Turn("r", "2026-12-07T10:45:00", "success", "<script>alert(1)</script>", verdict=GOOD)])
        assert "<script>alert" not in page and "&lt;script&gt;" in page

    def test_empty_window(self):
        assert "沒有需要看的回合" in self.page([])
