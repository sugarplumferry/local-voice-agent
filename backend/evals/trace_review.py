"""
LLM-as-judge review of real conversations traced to LangSmith (the logic;
evals/review_traces.py is the command line).

The 60-case eval checks grammar detection on clean, complete sentences. Real
turns are messier: the learner pauses mid-thought, or Whisper mishears a word,
and the coach then "corrects" something the learner never said. A judge model
reads each traced turn with its conversation history and decides:

  input    clear / unclear (fragment, likely misheard, noise). Unclear input is
           not the learner's grammar mistake and must not be corrected.
  grammar  ok / missed_error / false_correction / wrong_fix / corrected_unclear
  reply    1-5 for the spoken reply

Latency comes from the turn's timeline (TurnIO.mark): seconds from the audio
reaching the server to each milestone. The headline is `first_audio`, i.e. from
the moment the learner stopped talking until the coach starts speaking (plus the
browser's VAD silence window, which happens before the audio is sent).
"""

import html
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from evals.scoring import _pct  # same percentile as the eval report

# LangSmith feedback keys written per judged turn (see feedback_items).
FEEDBACK_KEYS = ("judge", "grammar_ok", "input_clear", "reply_quality", "first_audio_s")
GRAMMAR_VERDICTS = ("ok", "missed_error", "false_correction", "wrong_fix", "corrected_unclear")
INPUT_VERDICTS = ("clear", "unclear")

# Root runs that are one learner turn. "LangGraph" = traces from before the whole
# voice turn ran inside the graph (no audio timeline, transcript in the inputs).
TURN_RUN_NAMES = ("voice_turn", "chat_turn", "LangGraph")

JUDGE_PROMPT = """\
You review one turn of a spoken English-practice conversation between a learner \
(a non-native speaker) and an AI speaking coach.

The learner's words come from speech recognition (Whisper), cut when the learner \
paused. So the text may not be what they said: a word can be misheard (homophones, \
names, similar-sounding words), the sentence can stop mid-thought because the \
learner paused, or background noise can become words. On silence or noise Whisper \
also invents stock phrases from YouTube videos ("Thank you for watching", "See you \
in the next video", "Please subscribe"): treat those as noise ("unclear") unless \
the conversation makes them plausible. First decide whether the \
transcript is a complete, sensible utterance in this conversation ("clear") or not \
("unclear"). Short answers that fit the conversation ("Yes, I do.", "Maybe \
tomorrow.") are clear.

The coach should:
- reply naturally and briefly (the reply is spoken aloud) and keep the conversation going;
- add a grammar correction only when a complete utterance contains a clear grammar \
error, fixing it without changing the meaning;
- never correct a fragment or words that are probably a recognition error: that is \
not the learner's mistake. For unclear input a good reply answers the most likely \
meaning or briefly asks what they meant.

Casual spoken English (contractions, "gonna", dropped subjects in short answers) \
is not an error.

Return ONLY a JSON object:
{
  "input": "clear" | "unclear",
  "input_reason": "why it is unclear (fragment / likely misheard: which word / noise), or null",
  "likely_meant": "what the learner probably meant, if it differs from the transcript, or null",
  "grammar": "ok" | "missed_error" | "false_correction" | "wrong_fix" | "corrected_unclear",
  "expected_correction": "the corrected utterance when one was needed, else null",
  "reply_score": 1-5,
  "reply_issue": "the main problem with the spoken reply, or null",
  "comment": "one short sentence in Traditional Chinese (繁體中文) on the most important \
problem (input, grammar or reply); 沒問題 only if there is none"
}

grammar:
- ok: the decision and content are right (including no correction when none was needed)
- missed_error: a clear error in a complete utterance was not corrected
- false_correction: a correct utterance was "corrected"
- wrong_fix: the correction is wrong, unnatural, or changes the meaning
- corrected_unclear: a correction was given for unclear input
reply_score: 5 natural, relevant, short; 3 acceptable but generic, too long or \
misses something; 1 irrelevant, wrong or confusing.
"""

GRAMMAR_LABELS = {
    "ok": "修正判斷正確",
    "missed_error": "漏抓文法錯誤",
    "false_correction": "誤判：句子其實沒錯",
    "wrong_fix": "修正內容不對",
    "corrected_unclear": "修正了沒說清楚 / 聽錯的句子",
}

# (label, from milestone, to milestone). "start" = audio reached the server.
LATENCY_STAGES = [
    ("語音辨識", "start", "stt_done"),
    ("等你說完", "stt_done", "transcript"),
    ("讀取記憶", "transcript", "context_loaded"),
    ("LLM 寫出第一句", "context_loaded", "first_sentence"),
    ("TTS 合成第一句", "first_sentence", "first_audio"),
]


@dataclass
class Turn:
    run_id: str
    started: str  # ISO time
    status: str
    transcript: str
    reply: str | None = None
    feedback: str | None = None
    history: list[dict] = field(default_factory=list)
    llm_used: str | None = None
    timeline: dict[str, float] = field(default_factory=dict)
    error: str | None = None
    url: str | None = None
    verdict: dict | None = None  # judge output (parse_verdict), None = not judged
    judge_error: str | None = None

    @property
    def judgeable(self) -> bool:
        return self.status == "success" and bool(self.transcript) and bool(self.reply or self.feedback)


def turn_from_run(run: Any) -> Turn:
    """A LangSmith root run (anything with id, start_time, status, inputs,
    outputs, error) → Turn. voice_turn has the transcript in its outputs
    (transcribe_node sets it); older runs had it in the inputs."""
    out, inp = run.outputs or {}, run.inputs or {}
    return Turn(
        run_id=str(run.id),
        started=run.start_time.isoformat(timespec="seconds"),
        status=_status(run),
        transcript=(out.get("current_input") or inp.get("current_input") or "").strip(),
        reply=out.get("response_text"),
        feedback=out.get("feedback_text"),
        history=out.get("messages") or inp.get("messages") or [],
        llm_used=out.get("llm_used"),
        timeline=out.get("timeline") or {},
        error=run.error,
    )


def _status(run: Any) -> str:
    """success / error / cancelled / pending. The SmithDB query returns
    uppercase ("SUCCESS"), the old list_runs lowercase. A barge-in cancels the
    running turn (the learner kept talking); LangSmith records that as an error
    with CancelledError, or as CANCELLED / INTERRUPTED. It is not a failure."""
    status = (run.status or "").lower()
    if status in ("cancelled", "interrupted"):
        return "cancelled"
    if status == "error" and (run.error or "").startswith("CancelledError"):
        return "cancelled"
    return status


def judge_messages(turn: Turn, max_history: int = 6) -> list[BaseMessage]:
    lines = [
        f"{'Learner' if m.get('role') == 'user' else 'Coach'}: {m.get('content', '')}"
        for m in turn.history[-max_history:]
    ]
    history = "\n".join(lines) or "(none: this is the first turn)"
    correction = f'"{turn.feedback}"' if turn.feedback else "(none)"
    body = (
        f"Recent conversation (oldest first):\n{history}\n\n"
        f'Learner (speech recognition, this turn): "{turn.transcript}"\n'
        f'Coach\'s spoken reply: "{turn.reply or ""}"\n'
        f"Grammar correction shown to the learner: {correction}"
    )
    return [SystemMessage(content=JUDGE_PROMPT), HumanMessage(content=body)]


def _opt_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return None if not text or text.lower() in ("null", "none") else text


def parse_verdict(text: str) -> dict:
    """The judge's JSON answer → normalised verdict. Raises ValueError when it
    is not usable (the caller retries once)."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"no JSON object in judge output: {text[:200]!r}")
    try:
        raw = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"bad JSON from judge: {exc}") from exc
    verdict = {
        "input": str(raw.get("input", "")).strip().lower(),
        "grammar": str(raw.get("grammar", "")).strip().lower(),
    }
    if verdict["input"] not in INPUT_VERDICTS:
        raise ValueError(f"unknown input verdict {raw.get('input')!r}")
    if verdict["grammar"] not in GRAMMAR_VERDICTS:
        raise ValueError(f"unknown grammar verdict {raw.get('grammar')!r}")
    try:
        score = int(re.search(r"\d", str(raw.get("reply_score"))).group())
    except AttributeError as exc:
        raise ValueError(f"no reply_score: {raw.get('reply_score')!r}") from exc
    verdict["reply_score"] = min(max(score, 1), 5)
    for key in ("input_reason", "likely_meant", "expected_correction", "reply_issue", "comment"):
        verdict[key] = _opt_str(raw.get(key))
    return verdict


def is_problem(verdict: dict) -> bool:
    return verdict["grammar"] != "ok" or verdict["reply_score"] <= 2


def needs_attention(turn: Turn) -> bool:
    """Shown in the "look at these" list: failed, judged a problem, or unclear input."""
    if turn.status == "error" or turn.judge_error:
        return True
    return bool(turn.verdict) and (is_problem(turn.verdict) or turn.verdict["input"] == "unclear")


def feedback_items(turn: Turn) -> list[dict]:
    """Keyword arguments for Client.create_feedback, one dict per score.
    `judge` holds the whole verdict, so a later run can rebuild the report
    from LangSmith without judging again."""
    v = turn.verdict
    if not v:
        return []
    items = [
        {"key": "judge", "score": 0 if is_problem(v) else 1, "value": v, "comment": v["comment"]},
        {"key": "grammar_ok", "score": int(v["grammar"] == "ok"), "value": v["grammar"]},
        {"key": "input_clear", "score": int(v["input"] == "clear"), "value": v["input"]},
        {"key": "reply_quality", "score": round(v["reply_score"] / 5, 2), "comment": v["reply_issue"]},
    ]
    items[1]["comment"] = v["expected_correction"]
    items[2]["comment"] = v["likely_meant"] or v["input_reason"]
    if "first_audio" in turn.timeline:
        items.append({"key": "first_audio_s", "score": turn.timeline["first_audio"]})
    return items


def verdict_from_feedback(value: Any) -> dict | None:
    """The `judge` feedback value written by feedback_items, if it still parses."""
    if not isinstance(value, dict):
        return None
    try:
        return parse_verdict(json.dumps(value))
    except ValueError:
        return None


def latency_stages(timeline: dict[str, float]) -> list[tuple[str, float | None]]:
    """Seconds spent in each stage up to the first audio (None = not recorded)."""
    out = []
    for label, a, b in LATENCY_STAGES:
        t0 = 0.0 if a == "start" else timeline.get(a)
        t1 = timeline.get(b)
        out.append((label, round(t1 - t0, 3) if t0 is not None and t1 is not None else None))
    return out


def summarize(turns: list[Turn]) -> dict:
    judged = [t for t in turns if t.verdict]
    first_audio = [t.timeline["first_audio"] for t in turns if "first_audio" in t.timeline]
    with_stages = [latency_stages(t.timeline) for t in turns if "first_audio" in t.timeline]
    stage_means = {}
    for i, (label, _, _) in enumerate(LATENCY_STAGES):
        vals = [s[i][1] for s in with_stages if s[i][1] is not None]
        stage_means[label] = round(sum(vals) / len(vals), 3) if vals else None
    return {
        "n_turns": len(turns),
        "n_judged": len(judged),
        "n_failed": sum(t.status == "error" for t in turns),
        "n_cancelled": sum(t.status == "cancelled" for t in turns),
        "n_problems": sum(is_problem(t.verdict) for t in judged),
        "n_unclear": sum(t.verdict["input"] == "unclear" for t in judged),
        "grammar": dict(Counter(t.verdict["grammar"] for t in judged)),
        "reply_score_mean": round(sum(t.verdict["reply_score"] for t in judged) / len(judged), 2) if judged else None,
        "first_audio": {
            "n": len(first_audio),
            "p50": _pct(first_audio, 0.5),
            "p95": _pct(first_audio, 0.95),
            "max": max(first_audio) if first_audio else None,
        },
        "stage_means": stage_means,
        "answered_by": dict(Counter(t.llm_used for t in turns if t.llm_used)),
    }


# ─── HTML ────────────────────────────────────────────────────────────────────

STAGE_COLORS = ["#4C78A8", "#B279A2", "#9D755D", "#F58518", "#54A24B"]

CSS = """
:root{--bg:#f7f7f5;--card:#fff;--fg:#1d1d1b;--muted:#6b6b66;--line:#e3e2dc;--bad:#c2410c;--warn:#a16207;
--good:#15803d;--badbg:#fff1e8;--warnbg:#fdf6dc;--goodbg:#eaf6ee}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--card:#20201e;--fg:#ecebe6;--muted:#a3a29b;
--line:#34332f;--bad:#fb923c;--warn:#facc15;--good:#4ade80;--badbg:#3a2317;--warnbg:#332b10;--goodbg:#15301f}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:15px/1.55 system-ui,-apple-system,"Segoe UI","Noto Sans TC","Microsoft JhengHei",sans-serif}
main{max-width:1080px;margin:0 auto;padding:24px 16px 64px}h1{font-size:22px;margin:0 0 4px}
h2{font-size:17px;margin:32px 0 12px}.muted{color:var(--muted)}.small{font-size:13px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin-top:20px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.card .v{font-size:28px;font-weight:650;font-variant-numeric:tabular-nums}.card .k{color:var(--muted);font-size:13px}
.bar{display:flex;height:14px;border-radius:4px;overflow:hidden;background:var(--line)}
.bar span{display:block;height:100%}.bar.big{height:26px}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;margin-top:8px;font-size:13px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px}
.turn{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin-bottom:12px}
.turn .head{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:8px}
.row{display:grid;grid-template-columns:132px 1fr;gap:4px 12px;margin:2px 0}.row .k{color:var(--muted)}
.badge{font-size:12px;padding:2px 8px;border-radius:99px;white-space:nowrap}
.b-bad{background:var(--badbg);color:var(--bad)}.b-warn{background:var(--warnbg);color:var(--warn)}
.b-good{background:var(--goodbg);color:var(--good)}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:10px;
overflow:hidden}th,td{text-align:left;padding:8px 10px;border-top:1px solid var(--line);vertical-align:top}
th{font-weight:600;font-size:13px;color:var(--muted);border-top:none}td.num{font-variant-numeric:tabular-nums;
white-space:nowrap}a{color:inherit}.wrap{overflow-x:auto}
@media (max-width:640px){.row{grid-template-columns:1fr}.row .k{margin-top:6px}}
"""


def _e(text: Any) -> str:
    return html.escape("" if text is None else str(text))


def _secs(value: float | None) -> str:
    return "–" if value is None else f"{value:.2f}s"


def _speed_class(first_audio: float | None) -> str:
    if first_audio is None:
        return ""
    return "b-good" if first_audio <= 1.5 else "b-warn" if first_audio <= 2.5 else "b-bad"


def _bar(stages: list[tuple[str, float | None]], scale: float, big: bool = False) -> str:
    parts = []
    for (label, secs), color in zip(stages, STAGE_COLORS, strict=True):
        if secs:
            width = max(secs / scale * 100, 0.5)
            parts.append(f'<span title="{_e(label)} {secs:.2f}s" style="width:{width:.2f}%;background:{color}"></span>')
    return f'<div class="bar{" big" if big else ""}">{"".join(parts)}</div>'


def _badges(turn: Turn) -> str:
    out = []
    if turn.status == "error":
        out.append('<span class="badge b-bad">執行失敗</span>')
    if turn.status == "cancelled":
        out.append('<span class="badge b-warn">被打斷（你又開口了）</span>')
    if turn.judge_error:
        out.append('<span class="badge b-warn">評審失敗</span>')
    v = turn.verdict
    if v:
        if v["input"] == "unclear":
            out.append('<span class="badge b-warn">沒說清楚 / 可能聽錯</span>')
        cls = "b-good" if v["grammar"] == "ok" else "b-bad"
        out.append(f'<span class="badge {cls}">{_e(GRAMMAR_LABELS[v["grammar"]])}</span>')
        cls = "b-good" if v["reply_score"] >= 4 else "b-warn" if v["reply_score"] == 3 else "b-bad"
        out.append(f'<span class="badge {cls}">回覆 {v["reply_score"]}/5</span>')
    if "first_audio" in turn.timeline:
        fa = turn.timeline["first_audio"]
        out.append(f'<span class="badge {_speed_class(fa)}">說完→第一聲 {fa:.2f}s</span>')
    return "".join(out)


def _turn_card(turn: Turn) -> str:
    v = turn.verdict or {}
    rows = [("你說（Whisper）", f"“{_e(turn.transcript)}”" if turn.transcript else '<span class="muted">（空）</span>')]
    if v.get("likely_meant"):
        rows.append(("可能想說", _e(v["likely_meant"])))
    if v.get("input_reason"):
        rows.append(("為什麼不清楚", _e(v["input_reason"])))
    rows.append(("教練回覆", _e(turn.reply) or '<span class="muted">（無）</span>'))
    rows.append(("文法修正", _e(turn.feedback) or '<span class="muted">（無）</span>'))
    if v.get("expected_correction") and v.get("grammar") != "ok":
        rows.append(("應該修正成", _e(v["expected_correction"])))
    if v.get("reply_issue"):
        rows.append(("回覆問題", _e(v["reply_issue"])))
    if v.get("comment"):
        rows.append(("評審", f"<strong>{_e(v['comment'])}</strong>"))
    if turn.error:
        rows.append(("錯誤", f'<span class="small">{_e(turn.error[:400])}</span>'))
    if turn.judge_error:
        rows.append(("評審錯誤", f'<span class="small">{_e(turn.judge_error[:300])}</span>'))
    body = "".join(f'<div class="row"><div class="k">{k}</div><div>{val}</div></div>' for k, val in rows)
    link = f' · <a href="{_e(turn.url)}" target="_blank" rel="noopener">LangSmith</a>' if turn.url else ""
    when = turn.started.replace("T", " ")[:16]
    return (
        f'<div class="turn"><div class="head"><span class="muted small">{_e(when)}{link}</span>'
        f"{_badges(turn)}</div>{body}</div>"
    )


def render_html(turns: list[Turn], summary: dict, meta: dict) -> str:
    fa = summary["first_audio"]
    stage_means = [(label, summary["stage_means"].get(label)) for label, _, _ in LATENCY_STAGES]
    mean_total = sum(s for _, s in stage_means if s) or 1.0
    legend = "".join(
        f'<span><i style="background:{c}"></i>{_e(label)} {_secs(s)}</span>'
        for (label, s), c in zip(stage_means, STAGE_COLORS, strict=True)
    )
    attention = [t for t in turns if needs_attention(t)]
    max_fa = max([t.timeline["first_audio"] for t in turns if "first_audio" in t.timeline] or [1.0])

    rows = []
    for t in turns:
        v = t.verdict
        verdict = (
            ("沒說清楚 · " if v["input"] == "unclear" else "") + GRAMMAR_LABELS[v["grammar"]]
            if v
            else {"error": "執行失敗", "cancelled": "被打斷"}.get(t.status, "未評")
        )
        stages = latency_stages(t.timeline)
        lat = (
            f'<div class="small">{t.timeline["first_audio"]:.2f}s</div>{_bar(stages, max_fa)}'
            if "first_audio" in t.timeline
            else '<span class="muted">–</span>'
        )
        link = f'<a href="{_e(t.url)}" target="_blank" rel="noopener">↗</a>' if t.url else ""
        rows.append(
            f"<tr><td class='num small'>{_e(t.started.replace('T', ' ')[5:16])}</td><td>{_e(t.transcript)}</td>"
            f"<td class='small'>{_e(verdict)}</td><td class='num'>{v['reply_score'] if v else '–'}</td>"
            f"<td style='min-width:140px'>{lat}</td><td>{link}</td></tr>"
        )

    attention_html = "".join(_turn_card(t) for t in attention) or '<p class="muted">沒有需要看的回合。</p>'
    latency_note = (
        "從音訊送到伺服器開始算。實際體感還要加上瀏覽器判定你說完的靜音等待"
        "（設定裡的 Silence 滑桿，預設 300ms）和網路上傳時間。"
    )
    return f"""<!doctype html>
<html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>對話評分報告</title><style>{CSS}</style></head><body><main>
<h1>對話評分報告</h1>
<div class="muted small">{_e(meta.get("range", ""))} · 評審 {_e(meta.get("judge", ""))} · \
產生於 {_e(meta.get("generated", ""))}</div>
<div class="cards">
  <div class="card"><div class="k">說完 → 第一聲（中位數）</div>
    <div class="v">{_secs(fa["p50"])}</div><div class="k">p95 {_secs(fa["p95"])} · 最慢 {_secs(fa["max"])} \
· {fa["n"]} 回合</div></div>
  <div class="card"><div class="k">有問題的回合</div><div class="v">{summary["n_problems"]}<span class="k"> / \
{summary["n_judged"]}</span></div><div class="k">文法判斷錯或回覆 ≤ 2 分</div></div>
  <div class="card"><div class="k">沒說清楚 / 可能聽錯</div><div class="v">{summary["n_unclear"]}</div>
    <div class="k">不算你的文法錯誤</div></div>
  <div class="card"><div class="k">回覆平均分</div><div class="v">{summary["reply_score_mean"] or "–"}\
<span class="k"> / 5</span></div><div class="k">執行失敗 {summary["n_failed"]} · \
被打斷 {summary["n_cancelled"]} 回合</div></div>
</div>
<h2>時間花在哪裡（平均，到第一聲為止）</h2>
{_bar(stage_means, mean_total, big=True)}
<div class="legend">{legend}</div>
<p class="muted small">{latency_note}</p>
<h2>需要看的回合（{len(attention)}）</h2>
{attention_html}
<h2>全部回合（{len(turns)}）</h2>
<div class="wrap"><table><thead><tr><th>時間</th><th>你說</th><th>判定</th><th>回覆</th><th>說完→第一聲</th><th></th>
</tr></thead><tbody>{"".join(rows)}</tbody></table></div>
</main></body></html>
"""


def report_json(turns: list[Turn], summary: dict, meta: dict) -> dict:
    return {"meta": meta, "summary": summary, "turns": [asdict(t) for t in turns]}
