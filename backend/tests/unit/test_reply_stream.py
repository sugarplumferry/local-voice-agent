"""
Unit tests for graph/reply_stream.py — what the learner sees and hears while
the LLM is still writing.

What these protect:
  - No part of the GRAMMAR: marker or the correction ever reaches the chat
    bubble or TTS, however the stream is chunked.
  - Sentences go to TTS as soon as they are complete; the first one is cut at
    its first clause, so the first audio is short and fast to synthesize.
  - Nothing the model wrote before the marker is lost.
"""

import pytest

from graph.reply_stream import GRAMMAR_MARKER, ReplyStreamer, pop_first_clause, pop_sentences

CORRECTION = 'By the way, you could say: "I went to school."'


def run(chunks: list[str]) -> tuple[str, list[str]]:
    """Feed every chunk, then finish. Returns (all visible text, all sentences)."""
    r = ReplyStreamer()
    shown, spoken = "", []
    for c in chunks:
        visible, sentences = r.feed(c)
        shown += visible
        spoken += sentences
    visible, sentences = r.finish()
    return shown + visible, spoken + sentences


def every_split(text: str) -> list[list[str]]:
    """All ways of cutting `text` into two chunks, plus char-by-char."""
    return [[text[:i], text[i:]] for i in range(1, len(text))] + [list(text)]


# ─── Sentence boundary ───────────────────────────────────────────────────────


class TestPopSentences:
    @pytest.mark.parametrize(
        ("buf", "sentences", "rest"),
        [
            ("Hello.", ["Hello."], ""),
            ("Really? Wow!", ["Really?", "Wow!"], ""),
            ('He said "hi." Then', ['He said "hi."'], "Then"),
            ("(It works.) ok", ["(It works.)"], "ok"),
            ("Hello", [], "Hello"),
            ("Hi, how", [], "Hi, how"),
            ("It costs 3.5 million", [], "It costs 3.5 million"),  # no space after the dot
            # Regression: the boundary is in the middle of the buffer, not at its end.
            ("Broken one. Last s", ["Broken one."], "Last s"),
            ("One. Two. Thr", ["One.", "Two."], "Thr"),
        ],
    )
    def test_split(self, buf, sentences, rest):
        assert pop_sentences(buf) == (sentences, rest)


class TestPopFirstClause:
    @pytest.mark.parametrize(
        ("buf", "clause", "rest"),
        [
            ("That sounds exhausting, did you rest?", "That sounds exhausting,", "did you rest?"),
            ("That sounds exhausting; did", "That sounds exhausting;", "did"),
            ("Oh no, long day?", "", "Oh no, long day?"),  # too short to sound right on its own
            ("That sounds exhausting,", "", "That sounds exhausting,"),  # the next word may be a number: 1,000
            ("It costs 1,000 dollars, right?", "It costs 1,000 dollars,", "right?"),
            ("Nice! So tell me, what happened?", "", "Nice! So tell me, what happened?"),  # sentence ends first
            ("No comma here at all", "", "No comma here at all"),
        ],
    )
    def test_split(self, buf, clause, rest):
        assert pop_first_clause(buf) == (clause, rest)


# ─── ReplyStreamer ───────────────────────────────────────────────────────────


class TestReplyWithoutCorrection:
    @pytest.mark.parametrize("chunks", every_split("Sounds fun. What did you learn? Tell me more"))
    def test_everything_is_shown_and_spoken(self, chunks):
        shown, spoken = run(chunks)

        assert shown == "Sounds fun. What did you learn? Tell me more"
        assert spoken == ["Sounds fun.", "What did you learn?", "Tell me more"]

    @pytest.mark.parametrize("chunks", every_split("That sounds exhausting, did you rest? Tell me, was it fun?"))
    def test_only_the_first_sentence_is_cut_at_a_clause(self, chunks):
        shown, spoken = run(chunks)

        assert shown == "That sounds exhausting, did you rest? Tell me, was it fun?"
        assert spoken == ["That sounds exhausting,", "did you rest?", "Tell me, was it fun?"]

    def test_first_clause_is_released_before_the_sentence_ends(self):
        r = ReplyStreamer()

        _, sentences = r.feed("That sounds exhausting, did you get any rest at")

        assert sentences == ["That sounds exhausting,"]

    def test_first_sentence_is_released_before_the_stream_ends(self):
        r = ReplyStreamer()

        _, sentences = r.feed("Sounds fun. What did you ")

        assert sentences == ["Sounds fun."]

    def test_tail_is_held_back_until_finish(self):
        r = ReplyStreamer()

        visible, _ = r.feed("Hi there")

        assert len(visible) == len("Hi there") - (len(GRAMMAR_MARKER) - 1)
        assert r.finish()[0] == "Hi there"[len(visible) :]


class TestReplyWithCorrection:
    REPLY = "Nice! What did you study?"

    @pytest.mark.parametrize("chunks", every_split(f"Nice! What did you study?\nGRAMMAR: {CORRECTION}"))
    def test_correction_is_never_shown_or_spoken(self, chunks):
        shown, spoken = run(chunks)

        assert shown == self.REPLY
        assert spoken == ["Nice!", "What did you study?"]

    @pytest.mark.parametrize("chunks", every_split(f"That is great, keep going\nGRAMMAR: {CORRECTION}"))
    def test_first_clause_split_never_leaks_the_correction(self, chunks):
        shown, spoken = run(chunks)

        assert shown == "That is great, keep going"
        assert spoken == ["That is great,", "keep going"]

    def test_unpunctuated_reply_before_marker_is_spoken_without_waiting_for_finish(self):
        r = ReplyStreamer()

        _, sentences = r.feed(f"Nice one\nGRAMMAR: {CORRECTION}")

        assert sentences == ["Nice one"]
        assert r.marker_seen

    def test_chunks_after_the_marker_are_ignored(self):
        r = ReplyStreamer()
        r.feed("Okay.\nGRAMMAR: By the way")

        assert r.feed(", you could say ...") == ("", [])
        assert r.finish() == ("", [])

    def test_text_that_only_looks_like_a_marker_start_is_released(self):
        # "\nGRA" is held back, then turns out to be normal text.
        shown, _ = run(["Line one.\nGRA", "VY is tasty."])

        assert shown == "Line one.\nGRAVY is tasty."


class TestEdgeCases:
    def test_empty_chunks_are_ignored(self):
        assert run(["", "Hi.", ""]) == ("Hi.", ["Hi."])

    def test_empty_stream(self):
        assert run([]) == ("", [])
