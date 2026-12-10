// node --test frontend/tests/  (no build step, no dependencies)
const { test } = require("node:test");
const assert = require("node:assert/strict");
const { EchoGate, TurnTracker, ECHO_MARGIN_DB, BARGE_IN_MS, ECHO_TAIL_MS } = require("../turn-policy.js");

const THRESHOLD = -25;
const WINDOW_MS = 20;

/** Feed level windows of `db` for `ms`, starting at `t`; returns [end time, interrupts]. */
function levels(gate, { t, ms, db, playing }) {
    let interrupts = 0;
    for (let end = t + ms; t < end; t += WINDOW_MS) {
        if (gate.frame({ db, thresholdDb: THRESHOLD, now: t, playing })) interrupts++;
    }
    return [t, interrupts];
}

test("echo above the VAD threshold does not cut the agent off, and its utterance is dropped", () => {
    const gate = new EchoGate();
    const [t] = levels(gate, { t: 0, ms: 100, db: -60, playing: true });
    gate.speechStart(t);
    const [, interrupts] = levels(gate, { t, ms: 2000, db: THRESHOLD + ECHO_MARGIN_DB - 2, playing: true });
    assert.equal(interrupts, 0);
    assert.equal(gate.utterance(), "echo");
});

test("the learner talking over the agent cuts it off once, and the utterance is sent", () => {
    const gate = new EchoGate();
    let [t] = levels(gate, { t: 0, ms: 100, db: -60, playing: true });
    gate.speechStart(t);
    let interrupts;
    [t, interrupts] = levels(gate, { t, ms: BARGE_IN_MS + 200, db: THRESHOLD + ECHO_MARGIN_DB + 4, playing: true });
    assert.equal(interrupts, 1);
    assert.equal(gate.utterance(), "send");
});

test("a short loud burst over the agent is not a barge-in", () => {
    const gate = new EchoGate();
    gate.frame({ db: -60, thresholdDb: THRESHOLD, now: 0, playing: true });
    gate.speechStart(0);
    const [, interrupts] = levels(gate, { t: 0, ms: BARGE_IN_MS - 2 * WINDOW_MS, db: 0, playing: true });
    assert.equal(interrupts, 0);
    assert.equal(gate.utterance(), "echo");
});

test("speech that began before the agent started talking is always sent", () => {
    const gate = new EchoGate();
    gate.speechStart(0);
    levels(gate, { t: 0, ms: 1000, db: THRESHOLD + 2, playing: true });
    assert.equal(gate.utterance(), "send");
});

test("the echo tail right after playback counts as the agent; later speech does not", () => {
    const gate = new EchoGate();
    const [end] = levels(gate, { t: 0, ms: 500, db: -60, playing: true });
    gate.speechStart(end + ECHO_TAIL_MS / 2);
    assert.equal(gate.utterance(), "echo");
    gate.speechStart(end + ECHO_TAIL_MS + 100);
    assert.equal(gate.utterance(), "send");
});

test("each utterance starts with a clean gate", () => {
    const gate = new EchoGate();
    gate.speechStart(0);
    levels(gate, { t: 0, ms: 500, db: 0, playing: true });
    assert.equal(gate.utterance(), "send");
    const [t] = levels(gate, { t: 500, ms: 100, db: -60, playing: true });
    gate.speechStart(t);
    assert.equal(gate.utterance(), "echo");
});

// ── TurnTracker ────────────────────────────────────────────────────────────

function serverSays(turns, ...types) {
    return types.map(type => turns.accept(type));
}

test("the first utterance is a fresh turn", () => {
    assert.equal(new TurnTracker().utterance(), "fresh");
});

test("resuming after the transcript but before the agent speaks continues the same turn", () => {
    // Regression: with GPU Whisper the transcript arrives ~0.3 s after the
    // learner pauses, so "and finding a job is quite a..." / "difficult now."
    // became two turns and two bubbles.
    const turns = new TurnTracker();
    turns.utterance();
    serverSays(turns, "transcript_update", "transcript", "token", "token");
    assert.equal(turns.utterance(), "continue");
});

test("once the agent has spoken, the next utterance is a new turn", () => {
    const turns = new TurnTracker();
    turns.utterance();
    serverSays(turns, "transcript", "token", "audio");
    assert.equal(turns.utterance(), "fresh");
});

test("after done or error the next utterance is a new turn", () => {
    for (const end of ["done", "error"]) {
        const turns = new TurnTracker();
        turns.utterance();
        serverSays(turns, "transcript", end);
        assert.equal(turns.utterance(), "fresh", end);
    }
});

test("messages from the replaced turn are dropped until the server confirms the cancel", () => {
    const turns = new TurnTracker();
    turns.utterance();
    serverSays(turns, "transcript", "token");
    turns.utterance();  // continue: ws.py cancels the old run
    assert.deepEqual(serverSays(turns, "token", "audio", "feedback"), [false, false, false]);
    assert.deepEqual(serverSays(turns, "stop_playback", "transcript_update", "transcript", "audio"), [true, true, true, true]);
    assert.equal(turns.utterance(), "fresh", "the stale audio must not count as the agent speaking");
});

test("if the old turn finished before the cancel, its done is dropped and the new turn goes on", () => {
    const turns = new TurnTracker();
    turns.utterance();
    serverSays(turns, "transcript", "token");
    turns.utterance();
    assert.deepEqual(serverSays(turns, "done", "transcript", "token"), [false, true, true]);
    assert.equal(turns.utterance(), "continue");
});

test("a turn started with nothing running is not stale", () => {
    const turns = new TurnTracker();
    turns.utterance();
    assert.deepEqual(serverSays(turns, "transcript", "token", "audio", "done"), [true, true, true, true]);
});

test("after the learner cuts the agent off, the rest of its reply is not played", () => {
    // Recorded: the browser stopped the agent 0.34 s into the learner's sentence; the
    // old reply's next sentence arrived 0.6 s later and played in full, because that
    // reply finished before the learner's utterance reached the server.
    const turns = new TurnTracker();
    turns.utterance();
    serverSays(turns, "transcript", "token", "audio");
    turns.bargeIn();
    assert.deepEqual(serverSays(turns, "audio", "done"), [false, true]);
    assert.equal(turns.utterance(), "fresh");
    assert.deepEqual(serverSays(turns, "transcript", "audio"), [true, true], "the new reply plays");
});

test("a reply still running when the learner's utterance arrives stays dropped until the cancel", () => {
    const turns = new TurnTracker();
    turns.utterance();
    serverSays(turns, "transcript", "audio");
    turns.bargeIn();
    turns.utterance();
    assert.deepEqual(serverSays(turns, "audio", "stop_playback", "transcript", "audio"), [false, true, true, true]);
});

// ── Learner talks between the agent's sentences ──────────────────────────────

test("speech that starts while the agent is silent is the learner talking, until the utterance closes", () => {
    const gate = new EchoGate();
    gate.speechStart(1000);
    assert.equal(gate.learnerTalking(), true);
    gate.utterance();
    assert.equal(gate.learnerTalking(), false);
});

test("speech that starts while the agent is audible is not counted: it may be its echo", () => {
    const gate = new EchoGate();
    gate.frame({ db: -30, thresholdDb: THRESHOLD, now: 1000, playing: true });
    gate.speechStart(1100);
    assert.equal(gate.learnerTalking(), false);
});

test("the learner talking between the agent's sentences cuts the rest of the reply", () => {
    // Recorded: the learner began in a 1 s gap; the agent's next sentence started
    // 0.74 s into their sentence and played over them until the server cancelled.
    const turns = new TurnTracker();
    turns.utterance();
    serverSays(turns, "transcript", "audio");
    turns.played();
    assert.equal(turns.nextClip(false), "play");
    assert.equal(turns.nextClip(true), "cut");
    assert.deepEqual(serverSays(turns, "audio"), [false], "the rest of the reply is dropped");
});

test("before the agent has said anything, a learner who goes on makes it wait, not cut", () => {
    // The paused-sentence case: their utterance resends the whole sentence as the same turn.
    const turns = new TurnTracker();
    turns.utterance();
    serverSays(turns, "transcript", "audio");
    assert.equal(turns.nextClip(true), "wait");
    assert.equal(turns.nextClip(false), "play");
});
