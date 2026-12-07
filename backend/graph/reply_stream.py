"""
Turns the raw LLM token stream into what the learner sees and hears.

The model writes one reply and, if the learner made a grammar mistake, appends
a correction after GRAMMAR_MARKER. While streaming we must:
  - never show or speak any part of the marker or the correction, even though
    the marker can arrive split across chunks ("...fun.\\nGRA" + "MMAR: ...");
  - cut the visible text into sentences so TTS can start on the first sentence
    while the model is still writing the rest.

ReplyStreamer is pure (no I/O), so all of this is unit-tested on its own.
"""

import re

# Marker the LLM appends when it detects a grammar error. SYSTEM_PROMPT in
# nodes.py tells the model to use exactly this line format.
GRAMMAR_MARKER = "\nGRAMMAR:"

# Sentence boundary — . ! ? (optionally followed by closing quotes/parens), then
# whitespace or the end of the buffer.
_SENTENCE_BOUNDARY = re.compile(r'[.!?]["\')]*(?:\s+|$)')


def pop_sentences(buf: str) -> tuple[list[str], str]:
    """Split every complete sentence off the front of `buf`.

    Streamed chunks are arbitrary slices (e.g. "e. Last s"), so a sentence can
    end in the middle of a chunk — checking only the end of the buffer would
    merge several sentences into one TTS request and delay the first audio.
    Returns (complete_sentences, remainder)."""
    sentences: list[str] = []
    start = 0
    for m in _SENTENCE_BOUNDARY.finditer(buf):
        sentence = buf[start : m.end()].strip()
        if sentence:
            sentences.append(sentence)
        start = m.end()
    return sentences, buf[start:]


class ReplyStreamer:
    """Feed raw model chunks in; get back (text to show, sentences to speak).

    The last len(GRAMMAR_MARKER)-1 characters are held back until the next
    chunk shows whether they start a marker. Call finish() when the stream ends
    to release them."""

    def __init__(self) -> None:
        self._raw = ""  # every character the model produced
        self._shown = 0  # chars of _raw already released as visible text
        self._sentence_buf = ""  # visible text not yet cut into a sentence
        self.marker_seen = False  # everything after the marker is feedback, not reply

    def feed(self, chunk: str) -> tuple[str, list[str]]:
        if not chunk or self.marker_seen:
            return "", []
        self._raw += chunk

        marker_pos = self._raw.find(GRAMMAR_MARKER)
        if marker_pos >= 0:
            self.marker_seen = True
            visible = self._raw[self._shown : marker_pos]
            self._shown = marker_pos
        else:
            safe_end = max(self._shown, len(self._raw) - len(GRAMMAR_MARKER) + 1)
            visible = self._raw[self._shown : safe_end]
            self._shown = safe_end

        sentences: list[str] = []
        if visible:
            sentences, self._sentence_buf = pop_sentences(self._sentence_buf + visible)
        if self.marker_seen:
            # The reply is over: speak its last sentence even without punctuation.
            tail = self._sentence_buf.strip()
            if tail:
                sentences.append(tail)
            self._sentence_buf = ""
        return visible, sentences

    def finish(self) -> tuple[str, list[str]]:
        """Release held-back text and the unpunctuated last sentence."""
        if self.marker_seen:
            return "", []
        visible = self._raw[self._shown :]
        self._shown = len(self._raw)
        sentences, rest = pop_sentences(self._sentence_buf + visible)
        self._sentence_buf = ""
        if rest.strip():
            sentences.append(rest.strip())
        return visible, sentences
