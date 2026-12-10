// The real vad-processor.js, run in a fake AudioWorkletGlobalScope.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const SRC = fs.readFileSync(path.join(__dirname, "..", "vad-processor.js"), "utf8");
const RATE = 16000;
const QUANTUM = 128;  // samples per process() call, as in the browser

function makeVad(processorOptions) {
    const posted = [];
    const scope = {
        sampleRate: RATE,
        currentTime: 0,
        Float32Array,
        Math,
        AudioWorkletProcessor: class {
            constructor() { this.port = { postMessage: msg => posted.push(msg), onmessage: null }; }
        },
        registerProcessor(name, cls) { scope.Processor = cls; },
    };
    vm.runInNewContext(SRC, scope);
    const vad = new scope.Processor({ processorOptions });
    return {
        /** `ms` of a constant tone at `db` dBFS (silence for -Infinity). */
        sound(db, ms) {
            const amp = db === -Infinity ? 0 : 10 ** (db / 20);
            for (let n = 0; n < (ms / 1000) * RATE; n += QUANTUM) {
                vad.process([[new Float32Array(QUANTUM).fill(amp)]]);
                scope.currentTime += QUANTUM / RATE;
            }
        },
        config(msg) { vad.port.onmessage({ data: { type: "config", ...msg } }); },
        count(type) { return posted.filter(m => m.type === type).length; },
        /** Samples in each utterance sent so far. */
        utteranceSamples() { return posted.filter(m => m.type === "utterance").map(m => m.pcm.byteLength / 4); },
    };
}

const SPEECH = -10;
const QUIET = -Infinity;

function speakWithPause(vad, pauseMs) {
    vad.sound(SPEECH, 400);
    vad.sound(QUIET, pauseMs);
    vad.sound(SPEECH, 400);
    vad.sound(QUIET, 1500);  // longer than any Silence setting: the utterance closes
}

test("a pause shorter than the Silence setting keeps one utterance", () => {
    const vad = makeVad({ volumeThresholdDb: -25, silenceDurationMs: 1000 });
    speakWithPause(vad, 700);
    assert.equal(vad.count("utterance"), 1);
    assert.equal(vad.count("speech_start"), 1);
});

test("a pause longer than the Silence setting splits the utterance", () => {
    const vad = makeVad({ volumeThresholdDb: -25, silenceDurationMs: 300 });
    speakWithPause(vad, 700);
    assert.equal(vad.count("utterance"), 2);
    assert.equal(vad.count("speech_start"), 2);
});

test("moving the Silence slider while listening takes effect", () => {
    const vad = makeVad({ volumeThresholdDb: -25, silenceDurationMs: 300 });
    vad.config({ silenceDurationMs: 1000 });
    speakWithPause(vad, 700);
    assert.equal(vad.count("utterance"), 1);
});

test("a click shorter than the onset window starts nothing", () => {
    const vad = makeVad({ volumeThresholdDb: -25, silenceDurationMs: 300 });
    vad.sound(SPEECH, 10);
    vad.sound(QUIET, 1000);
    assert.equal(vad.count("speech_start"), 0);
    assert.equal(vad.count("utterance"), 0);
});

test("every Silence setting closes the utterance after that pause, not before", () => {
    // Every slider value (index.html: 300..1000 step 100). The pause is checked
    // once per analysis window (~20 ms, rounded up to whole 128-sample blocks),
    // so the cut can come up to two windows late, but never early.
    for (let silenceMs = 300; silenceMs <= 1000; silenceMs += 100) {
        const shorter = makeVad({ volumeThresholdDb: -25, silenceDurationMs: silenceMs });
        shorter.sound(SPEECH, 400);
        shorter.sound(QUIET, silenceMs - 20);
        assert.equal(shorter.count("utterance"), 0, `${silenceMs} ms setting closed after a ${silenceMs - 20} ms pause`);

        const longer = makeVad({ volumeThresholdDb: -25, silenceDurationMs: silenceMs });
        longer.sound(SPEECH, 400);
        longer.sound(QUIET, silenceMs + 60);
        assert.equal(longer.count("utterance"), 1, `${silenceMs} ms setting still open after a ${silenceMs + 60} ms pause`);
    }
});

test("speech quieter than the threshold counts as pause", () => {
    // A trailing-off word below the threshold doesn't hold the utterance open.
    const vad = makeVad({ volumeThresholdDb: -25, silenceDurationMs: 500 });
    vad.sound(SPEECH, 400);
    vad.sound(-30, 560);  // 500 ms + slack
    assert.equal(vad.count("utterance"), 1);
});

test("speech longer than the buffer is sent in parts, none of it dropped", () => {
    // Regression: past maxBufferSeconds the oldest audio was dropped, so a long
    // answer without a pause reached Whisper without its first sentences.
    const vad = makeVad({ volumeThresholdDb: -25, silenceDurationMs: 500, maxBufferSeconds: 20 });
    vad.sound(SPEECH, 25000);
    vad.sound(QUIET, 1000);

    const parts = vad.utteranceSamples();
    assert.equal(parts.length, 2);
    assert.ok(parts[0] <= 20 * RATE + QUANTUM * 3, `first part ${parts[0]} samples, over the 20 s buffer`);
    const spoken = Math.ceil((25000 / 1000) * RATE / QUANTUM) * QUANTUM;
    assert.ok(parts[0] + parts[1] >= spoken, `sent ${parts[0] + parts[1]} of ${spoken} spoken samples`);
    assert.equal(vad.count("speech_start"), 1);  // one speech, still one onset
});
