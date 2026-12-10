/**
 * The learner's voice for the fake microphone.
 *
 * Chrome's fake capture device plays a WAV file as if it came from the mic
 * (--use-file-for-fake-audio-capture). Each sentence is synthesized once by
 * the stack's own Speaches TTS and cached in .audio/, padded with silence so
 * the VAD sees a clean start and end.
 */
const crypto = require("node:crypto");
const fs = require("node:fs");
const path = require("node:path");

const AUDIO_DIR = path.join(__dirname, ".audio");
const SPEACHES_URL = process.env.E2E_SPEACHES_URL || "http://localhost:8000";
const TTS_MODEL = "speaches-ai/Kokoro-82M-v1.0-ONNX-fp16";
const TTS_VOICE = "af_heart";
const LEAD_SILENCE_S = 1.0;   // mic opens and the worklet connects before the learner speaks
const TAIL_SILENCE_S = 1.0;   // then the VAD's Silence window ends the utterance

function speechPath(text) {
    const hash = crypto.createHash("sha1").update(`${TTS_VOICE}|${text}`).digest("hex").slice(0, 12);
    return path.join(AUDIO_DIR, `${hash}.wav`);
}

/** 16-bit PCM WAV → { sampleRate, channels, pcm: Buffer }. */
function parseWav(buf) {
    if (buf.toString("ascii", 0, 4) !== "RIFF" || buf.toString("ascii", 8, 12) !== "WAVE") {
        throw new Error("Speaches did not return a WAV file");
    }
    let fmt = null;
    for (let off = 12; off + 8 <= buf.length; ) {
        const id = buf.toString("ascii", off, off + 4);
        const size = buf.readUInt32LE(off + 4);
        const body = off + 8;
        if (id === "fmt ") {
            fmt = {
                format: buf.readUInt16LE(body),
                channels: buf.readUInt16LE(body + 2),
                sampleRate: buf.readUInt32LE(body + 4),
                bits: buf.readUInt16LE(body + 14),
            };
        } else if (id === "data") {
            if (!fmt || fmt.format !== 1 || fmt.bits !== 16) throw new Error("expected 16-bit PCM WAV");
            // Streaming encoders may write a placeholder size; trust the file length instead.
            const end = Math.min(buf.length, size > 0 && size < 0xffffffff ? body + size : buf.length);
            return { sampleRate: fmt.sampleRate, channels: fmt.channels, pcm: buf.subarray(body, end) };
        }
        off = body + size + (size % 2);
    }
    throw new Error("WAV has no data chunk");
}

function buildWav({ sampleRate, channels, pcm }) {
    const header = Buffer.alloc(44);
    header.write("RIFF", 0, "ascii");
    header.writeUInt32LE(36 + pcm.length, 4);
    header.write("WAVE", 8, "ascii");
    header.write("fmt ", 12, "ascii");
    header.writeUInt32LE(16, 16);
    header.writeUInt16LE(1, 20);
    header.writeUInt16LE(channels, 22);
    header.writeUInt32LE(sampleRate, 24);
    header.writeUInt32LE(sampleRate * channels * 2, 28);
    header.writeUInt16LE(channels * 2, 32);
    header.writeUInt16LE(16, 34);
    header.write("data", 36, "ascii");
    header.writeUInt32LE(pcm.length, 40);
    return Buffer.concat([header, pcm]);
}

function silence(seconds, { sampleRate, channels }) {
    return Buffer.alloc(Math.round(seconds * sampleRate) * channels * 2);
}

async function ensureSpeech(text) {
    const out = speechPath(text);
    if (fs.existsSync(out)) return out;
    const res = await fetch(`${SPEACHES_URL}/v1/audio/speech`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ model: TTS_MODEL, voice: TTS_VOICE, input: text, response_format: "wav" }),
    });
    if (!res.ok) throw new Error(`Speaches TTS failed: HTTP ${res.status} ${await res.text()}`);
    const wav = parseWav(Buffer.from(await res.arrayBuffer()));
    const padded = { ...wav, pcm: Buffer.concat([silence(LEAD_SILENCE_S, wav), wav.pcm, silence(TAIL_SILENCE_S, wav)]) };
    fs.mkdirSync(AUDIO_DIR, { recursive: true });
    fs.writeFileSync(out, buildWav(padded));
    return out;
}

/** Launch args that make Chromium's microphone say `text` once (then silence). */
function fakeMicArgs(text) {
    return [
        "--use-fake-ui-for-media-stream",
        "--use-fake-device-for-media-stream",
        `--use-file-for-fake-audio-capture=${speechPath(text)}%noloop`,
    ];
}

module.exports = { ensureSpeech, fakeMicArgs, speechPath };
