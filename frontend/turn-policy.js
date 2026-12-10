/**
 * Turn decisions the UI makes from mic levels and server messages. No DOM or
 * Web Audio here, so `node --test frontend/tests/` drives them directly.
 *
 *   EchoGate     — is this mic activity the learner, or the agent's own voice
 *                  coming back through the speaker?
 *   TurnTracker  — does a new utterance continue the learner's thought, or
 *                  start a new turn? Which server messages belong to the turn
 *                  on screen?
 */

const ECHO_MARGIN_DB = 8;    // while the agent is audible, barge-in needs this much above the VAD threshold...
const BARGE_IN_MS    = 300;  // ...sustained this long
const ECHO_TAIL_MS   = 400;  // after playback stops, the room / echo-canceller tail still counts as audible

class EchoGate {
    constructor({ marginDb = ECHO_MARGIN_DB, bargeInMs = BARGE_IN_MS, tailMs = ECHO_TAIL_MS } = {}) {
        this.marginDb  = marginDb;
        this.bargeInMs = bargeInMs;
        this.tailMs    = tailMs;
        this._audibleUntil = -Infinity;
        this._reset();
    }

    /** One VAD level window. Returns true when the agent should be cut off now. */
    frame({ db, thresholdDb, now, playing }) {
        if (playing) this._audibleUntil = now + this.tailMs;
        if (!this._audible(now) || db < thresholdDb + this.marginDb) {
            this._strongSince = null;
            return false;
        }
        if (this._strongSince === null) this._strongSince = now;
        if (!this._bargedIn && now - this._strongSince >= this.bargeInMs) {
            this._bargedIn = true;
            return true;
        }
        return false;
    }

    /** The VAD decided speech started (worklet "speech_start"). */
    speechStart(now) {
        this._startedAudible = this._audible(now);
        this._inSpeech       = true;
    }

    /** The learner is talking now: the VAD heard speech start while the agent was
     *  silent (so not its echo), and the utterance has not closed yet. */
    learnerTalking() {
        return this._inSpeech && !this._startedAudible;
    }

    /** The VAD closed an utterance: "send" it, or drop it as the agent's own
     *  voice (it started while the agent was audible and never got loud enough
     *  to barge in). */
    utterance() {
        const echo = this._startedAudible && !this._bargedIn;
        this._reset();
        return echo ? "echo" : "send";
    }

    _audible(now) { return now <= this._audibleUntil; }

    _reset() {
        this._strongSince    = null;
        this._bargedIn       = false;
        this._startedAudible = false;
        this._inSpeech       = false;
    }
}

class TurnTracker {
    constructor() {
        this._open    = false;  // a turn was sent and its `done` has not arrived
        this._audible = false;  // the agent has started speaking in this turn
        this._stale   = false;  // the server may still stream the turn we replaced
        this._muted   = false;  // the learner cut the agent off; its reply is still arriving
        this._played  = false;  // a clip of this turn has started playing
    }

    /** A clip of the agent's reply started playing. */
    played() {
        this._played = true;
    }

    /** May the next queued clip start? EchoGate only cuts the agent off while it
     *  is audible, so a learner who starts talking in the gap between two of its
     *  sentences was talked over by the next one (recorded: 3 of 7 barge-ins).
     *   "play" — nobody is talking.
     *   "wait" — the learner is talking and the agent has not said anything yet
     *            this turn: they paused and went on, and their utterance will
     *            resend the whole sentence (see utterance()).
     *   "cut"  — the agent was mid-reply: a barge-in; the rest of it is dropped. */
    nextClip(learnerTalking) {
        if (!learnerTalking) return "play";
        if (!this._played) return "wait";
        this.bargeIn();
        return "cut";
    }

    /** The learner talked over the agent and the browser stopped it (EchoGate).
     *  The server only cancels the reply once their utterance arrives, and a reply
     *  that finishes first is never cancelled, so its remaining sentences keep
     *  coming: drop them, or the agent starts talking again mid-sentence. */
    bargeIn() {
        this._muted = true;
    }

    /** A new utterance passed the echo gate. "continue": the learner paused and
     *  went on before the agent said anything, so resend the combined audio as
     *  the same turn. "fresh": a new turn (barge-in if the agent was speaking).
     *  Decided on the client, not by whether the server already sent
     *  `transcript`: with fast STT the transcript is out long before the
     *  learner resumes. */
    utterance() {
        const kind = this._open && !this._audible ? "continue" : "fresh";
        this._stale   = this._open;  // ws.py cancels the running turn and answers stop_playback
        this._muted   = false;
        this._played  = false;
        this._open    = true;
        this._audible = false;
        return kind;
    }

    /** Should the UI handle this server message? Messages from the replaced
     *  turn are dropped until the server confirms the cancel (stop_playback),
     *  or until that turn's own `done` shows it finished before the cancel. */
    accept(type) {
        if (type === "stop_playback") { this._stale = false; return true; }
        if (this._stale) {
            if (type === "done") this._stale = false;
            return false;
        }
        if (type === "audio" && this._muted) return false;
        if (type === "audio" && this._open) this._audible = true;
        // ws.py sends `error` instead of `done` when a turn fails: it ends the turn too.
        if (type === "done" || type === "error") { this._open = false; this._audible = false; }
        return true;
    }
}

if (typeof module !== "undefined") module.exports = { EchoGate, TurnTracker, ECHO_MARGIN_DB, BARGE_IN_MS, ECHO_TAIL_MS };
