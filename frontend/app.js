/**
 * Local Voice Agent — main app logic (AudioWorklet + WebSocket edition).
 *
 * Transcription display uses a live-caption pattern:
 *   transcript_update → stream partial text into a dimmed preview span (extend/correct)
 *   transcript        → un-dim if preview matches, or retype corrected final text
 */

const _wsProto      = location.protocol === "https:" ? "wss:" : "ws:";
const BACKEND_WS    = `${_wsProto}//${location.host}/ws`;

function _genUuid() {
    if (typeof crypto.randomUUID === "function") return crypto.randomUUID();
    return "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx".replace(/[xy]/g, c => {
        const r = crypto.getRandomValues(new Uint8Array(1))[0] & 15;
        return (c === "x" ? r : (r & 0x3 | 0x8)).toString(16);
    });
}

// SESSION_ID is fresh every page load — scopes short-term conversation history.
const SESSION_ID = _genUuid();

// USER_ID is persisted in localStorage — scopes long-term user facts that
// should survive across sessions and even browser reloads.
const USER_ID_KEY = "voice_agent_user_id";
const USER_ID = (() => {
    let id = localStorage.getItem(USER_ID_KEY);
    if (!id) {
        id = _genUuid();
        localStorage.setItem(USER_ID_KEY, id);
    }
    return id;
})();

const VU_BARS       = 24;
const SETTINGS_KEY  = "voice_agent_settings";
const VOLUME_KEY    = "voice_agent_volume";   // 0–100, persisted across sessions
const SILENCE_KEY   = "voice_agent_silence";  // ms, persisted across sessions

// ── Settings ──────────────────────────────────────────────────────────────────

function _defaultSettings() {
    return {
        openai_api_key: "",
        groq_api_key:   "",
        stt:        "local",
        tts:        "local",
        tts_voice:  "alloy",
        llm:        "local",
        llm_model:  "gpt-4o-mini",
        groq_model: "openai/gpt-oss-20b",
    };
}

// Groq shut these down on 2026-08-16; settings saved before then still hold them.
const RETIRED_GROQ_MODELS = new Set(["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]);

let currentSettings = (() => {
    let s;
    try { s = { ..._defaultSettings(), ...JSON.parse(localStorage.getItem(SETTINGS_KEY)) }; }
    catch { return _defaultSettings(); }
    if (RETIRED_GROQ_MODELS.has(s.groq_model)) s.groq_model = _defaultSettings().groq_model;
    return s;
})();

// ── State ─────────────────────────────────────────────────────────────────────

let audioCtx           = null;
let workletNode        = null;
let stream             = null;
let ws                 = null;
let isListening        = false;
let currentThresholdDb = -25;
let turnPcm            = null;
let currentSource      = null;
const audioQueue       = [];
let echoGate           = new EchoGate();    // turn-policy.js: learner or the agent's own echo?
let turns              = new TurnTracker(); // turn-policy.js: continue or new turn, stale messages
let _isSpeaking         = false; // edge-debounced voice activity, mirrored to backend
let _lastVoiceTs        = 0;     // ms — last frame with db > threshold
const SPEAKING_DECAY_MS = 150;   // silence this long flips _isSpeaking back to false

// ── DOM refs ──────────────────────────────────────────────────────────────────

const btnStart       = document.getElementById("btn-start");
const statusEl       = document.getElementById("status");
const conversationEl = document.getElementById("conversation");
const vuMeterEl      = document.getElementById("vu-meter");
const slSilence      = document.getElementById("sl-silence");
const lblSilence     = document.getElementById("lbl-silence");
const slVolume       = document.getElementById("sl-volume");
const lblVolume      = document.getElementById("lbl-volume");
const lblThreshold   = document.getElementById("lbl-threshold");
const threshMarkerEl = document.getElementById("threshold-marker");

// Restore saved volume (0–100 percent) → currentVolume in 0.0–1.0 for GainNode
const _savedVol  = parseInt(localStorage.getItem(VOLUME_KEY), 10);
let currentVolume = Number.isFinite(_savedVol)
    ? Math.max(0, Math.min(100, _savedVol)) / 100
    : 1.0;
slVolume.value      = Math.round(currentVolume * 100);
lblVolume.textContent = `${slVolume.value}%`;

// Restore saved Silence (VAD end-of-utterance pause); the range input clamps it.
const _savedSilence = parseInt(localStorage.getItem(SILENCE_KEY), 10);
if (Number.isFinite(_savedSilence)) slSilence.value = _savedSilence;
lblSilence.textContent = `${slSilence.value}ms`;

// ── TypeAnimator ──────────────────────────────────────────────────────────────
// Streams text into the DOM at ~50 cps / 25 fps.
// add(text, writeFn, instant) — writeFn(chunk) receives each chunk to write.
// Callers close over their target element so the animator stays DOM-agnostic.

function makeTypeAnimator(cps = 50, fps = 25) {
    const CHUNK = Math.max(1, Math.round(cps / fps));
    const FRAME = 1000 / fps;
    let queue = [];   // [{text, writeFn, pos}]
    let raf   = null;
    let last  = 0;

    function tick(now) {
        raf = null;
        if (!queue.length) return;
        if (now - last < FRAME) { raf = requestAnimationFrame(tick); return; }
        last = now;
        const item = queue[0];
        const end  = Math.min(item.pos + CHUNK, item.text.length);
        item.writeFn(item.text.slice(item.pos, end));
        item.pos = end;
        if (item.pos >= item.text.length) queue.shift();
        if (queue.length) raf = requestAnimationFrame(tick);
    }

    return {
        add(text, writeFn, instant = false) {
            if (!text) return;
            if (instant) { writeFn(text); return; }
            queue.push({ text, writeFn, pos: 0 });
            if (!raf) raf = requestAnimationFrame(tick);
        },
        clearQueue() {
            queue = [];
            if (raf) { cancelAnimationFrame(raf); raf = null; }
        },
        flush() {
            const q = queue;
            queue = [];
            if (raf) { cancelAnimationFrame(raf); raf = null; }
            q.forEach(({ text, writeFn, pos }) => writeFn(text.slice(pos)));
        },
    };
}

const typer = makeTypeAnimator();

// ── Live-region state ─────────────────────────────────────────────────────────
// Mirrors the Tkinter "live_start mark + _live_active/_live_text" pattern.

let _liveActive = false;   // preview span is open
let _liveText   = "";      // text currently shown in the preview span
let _liveSpan   = null;    // <span class="preview"> anchored inside .body

function _resetLive() {
    _liveActive = false;
    _liveText   = "";
    _liveSpan   = null;
}

// ── VU meter init ─────────────────────────────────────────────────────────────

for (let i = 0; i < VU_BARS; i++) {
    const b = document.createElement("div");
    b.className = "vu-bar";
    vuMeterEl.insertBefore(b, threshMarkerEl);
}
const vuBars = Array.from(vuMeterEl.querySelectorAll(".vu-bar"));

function _dbFraction(db) {
    return Math.max(0, Math.min(1, (db + 60) / 60));
}

function updateVu(db) {
    // Same comparison as the VAD worklet, so "voice" colour == VAD sees voice.
    const isVoice   = db >= currentThresholdDb;
    const active    = Math.round(_dbFraction(db) * VU_BARS);
    const threshBar = Math.round(_dbFraction(currentThresholdDb) * VU_BARS);
    vuBars.forEach((b, i) => {
        if (i >= active)                    b.style.background = "var(--meter-off)";
        else if (isVoice && i >= threshBar) b.style.background = "var(--meter-voice)";
        else                                b.style.background = "var(--meter-on)";
    });
}

function _positionMarker() {
    threshMarkerEl.style.left = `${_dbFraction(currentThresholdDb) * 100}%`;
    lblThreshold.textContent  = `${Math.round(currentThresholdDb)}dB`;
}

// ── Threshold drag on VU meter ────────────────────────────────────────────────

function _applyThresholdFromX(clientX) {
    const rect = vuMeterEl.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    currentThresholdDb = Math.max(-60, Math.min(-10, Math.round(frac * 60 - 60)));
    workletNode?.port.postMessage({ type: "config", thresholdDb: currentThresholdDb });
    _positionMarker();
}

let _dragging = false;

vuMeterEl.addEventListener("mousedown", e => {
    _dragging = true; vuMeterEl.classList.add("dragging"); _applyThresholdFromX(e.clientX);
});
document.addEventListener("mousemove",  e => { if (_dragging) _applyThresholdFromX(e.clientX); });
document.addEventListener("mouseup",    ()  => { _dragging = false; vuMeterEl.classList.remove("dragging"); });
vuMeterEl.addEventListener("touchstart", e => {
    _dragging = true; vuMeterEl.classList.add("dragging"); _applyThresholdFromX(e.touches[0].clientX);
}, { passive: true });
document.addEventListener("touchmove", e => {
    if (_dragging) { e.preventDefault(); _applyThresholdFromX(e.touches[0].clientX); }
}, { passive: false });
document.addEventListener("touchend", () => { _dragging = false; vuMeterEl.classList.remove("dragging"); });

_positionMarker();

// ── Silence slider ────────────────────────────────────────────────────────────

slSilence.addEventListener("input", () => {
    lblSilence.textContent = `${slSilence.value}ms`;
    localStorage.setItem(SILENCE_KEY, slSilence.value);
    workletNode?.port.postMessage({ type: "config", silenceDurationMs: Number(slSilence.value) });
});

slVolume.addEventListener("input", () => {
    currentVolume = Number(slVolume.value) / 100;
    lblVolume.textContent = `${slVolume.value}%`;
    localStorage.setItem(VOLUME_KEY, slVolume.value);
    // Apply live to the currently-playing chunk; queued chunks pick it up on start.
    if (currentSource?.gain) currentSource.gain.gain.value = currentVolume;
});

// ── Button ────────────────────────────────────────────────────────────────────

btnStart.addEventListener("click", () => {
    if (isListening) stopRecording();
    else startRecording();
});

// ── Recording ─────────────────────────────────────────────────────────────────

async function startRecording() {
    try {
        // Request browser DSP explicitly — defaults vary by browser/OS, and
        // without echo cancellation the agent's own TTS (esp. phone speaker)
        // leaks back into the VAD and triggers false barge-ins.
        stream = await navigator.mediaDevices.getUserMedia({
            audio: {
                echoCancellation: true,
                noiseSuppression: true,
                autoGainControl:  true,
                channelCount:     1,
            },
            video: false,
        });
    } catch (err) {
        setStatus(`Mic denied: ${err.message}`);
        return;
    }

    audioCtx = new AudioContext();
    if (audioCtx.state === "suspended") await audioCtx.resume();

    try {
        await audioCtx.audioWorklet.addModule("vad-processor.js");
    } catch (err) {
        setStatus(`Worklet load failed: ${err.message}`);
        stream.getTracks().forEach(t => t.stop());
        audioCtx.close();
        stream = audioCtx = null;
        return;
    }

    workletNode = new AudioWorkletNode(audioCtx, "vad-processor", {
        processorOptions: {
            volumeThresholdDb: currentThresholdDb,
            silenceDurationMs: Number(slSilence.value),
        },
    });
    workletNode.port.onmessage = onWorkletMessage;
    audioCtx.createMediaStreamSource(stream).connect(workletNode);

    connectWS();

    isListening = true;
    btnStart.classList.add("listening");
    btnStart.textContent = "⏹";
    btnStart.setAttribute("aria-label", "Stop listening");
    setStatus("Connecting…");
}

function stopRecording() {
    typer.clearQueue();
    _resetLive();

    workletNode?.disconnect();
    workletNode = null;
    stream?.getTracks().forEach(t => t.stop());
    stream = null;
    audioCtx?.close();
    audioCtx = null;
    ws?.close();
    ws = null;

    isListening   = false;
    echoGate      = new EchoGate();
    turns         = new TurnTracker();
    activeUserEl  = null;
    activeAgentEl = null;
    turnPcm       = null;

    btnStart.classList.remove("listening");
    btnStart.textContent = "🎙";
    btnStart.setAttribute("aria-label", "Start listening");
    setStatus("Ready");
    updateVu(-Infinity);
}

// ── WebSocket ─────────────────────────────────────────────────────────────────

function connectWS() {
    ws = new WebSocket(BACKEND_WS);
    ws.onopen  = () => {
        console.log(`[WS] connected  session=${SESSION_ID}  user=${USER_ID}`);
        ws.send(JSON.stringify({
            type: "init_session",
            session_id: SESSION_ID,
            user_id:    USER_ID,
            settings:   currentSettings,
        }));
        setStatus("Listening…");
    };
    ws.onmessage = ({ data }) => onWSMessage(JSON.parse(data));
    ws.onclose   = () => {
        console.log("[WS] closed");
        if (isListening) setStatus("Disconnected — reload to reconnect");
    };
    ws.onerror   = (e) => { console.error("[WS] error", e); setStatus("WebSocket error"); };
}

// ── Worklet messages ──────────────────────────────────────────────────────────

let activeUserEl        = null;
let activeAgentEl       = null;

function _sendVoiceState(active) {
    if (ws?.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "voice_state", active }));
    }
}

function onWorkletMessage({ data }) {
    if (data.type === "db") {
        updateVu(data.value);
        const now = Date.now();
        // The mic also hears the agent. While it is audible only a clearly
        // louder, sustained voice cuts it off (EchoGate in turn-policy.js).
        if (echoGate.frame({ db: data.value, thresholdDb: currentThresholdDb, now, playing: !!currentSource })) {
            console.log("[VAD] barge-in: learner talking over the agent");
            stopCurrentAudio();
            turns.bargeIn();
        }
        if (data.value >= currentThresholdDb) {
            _lastVoiceTs = now;
            if (!_isSpeaking) { _isSpeaking = true; _sendVoiceState(true); }
        } else if (_isSpeaking && now - _lastVoiceTs > SPEAKING_DECAY_MS) {
            _isSpeaking = false; _sendVoiceState(false);
        }

    } else if (data.type === "speech_start") {
        echoGate.speechStart(Date.now());

    } else if (data.type === "utterance") {
        const float32 = new Float32Array(data.pcm);
        if (float32.length === 0) return;
        if (echoGate.utterance() === "echo") {
            console.log("[VAD] utterance dropped: began while the agent was speaking and never got loud enough to barge in");
            return;
        }

        typer.flush();
        _resetLive();
        const kind = turns.utterance();  // always: the tracker must see every utterance it sends
        if (kind === "continue" && activeUserEl) {
            // The learner paused and went on before the agent said anything:
            // same thought, same bubbles. Resend all of it so Whisper gets the
            // whole sentence; ws.py cancels the run on the first part.
            console.log(`[VAD] continuing turn  +${float32.length} samples  total=${(turnPcm?.length ?? 0) + float32.length}`);
            const prev = turnPcm ?? new Float32Array(0);
            const combined = new Float32Array(prev.length + float32.length);
            combined.set(prev);
            combined.set(float32, prev.length);
            turnPcm = combined;
            if (activeAgentEl) {
                // The "transcript" case clears and re-activates this bubble.
                activeAgentEl.querySelector(".body").classList.remove("cursor");
                activeAgentEl.classList.add("interrupted");
            }
        } else {
            // New turn: the first utterance, or the learner spoke after the agent did.
            console.log(`[VAD] fresh turn  ${float32.length} samples`);
            if (activeAgentEl) {
                // Interrupt the in-progress agent response and leave it dimmed
                activeAgentEl.querySelector(".body").classList.remove("cursor");
                activeAgentEl.classList.add("interrupted");
                activeAgentEl = null;
            }
            turnPcm      = float32;
            activeUserEl = appendMsg("user", "");
        }

        // turnPcm stays at the native rate (it is re-combined on continuing
        // turns); only the upload copy is downsampled to 16 kHz.
        const wavBuf = float32ToWav(
            downsample(turnPcm, audioCtx.sampleRate),
            Math.min(audioCtx.sampleRate, STT_SAMPLE_RATE),
        );
        console.log(`[WS] sending WAV  ${wavBuf.byteLength} bytes`);
        if (ws?.readyState === WebSocket.OPEN) ws.send(wavBuf);
        setStatus("Transcribing…");
    }
}

// ── WebSocket messages ────────────────────────────────────────────────────────

function onWSMessage(msg) {
    if (!turns.accept(msg.type)) {
        console.log(`[WS ←] ${msg.type} dropped: from the turn that was just replaced`);
        return;
    }
    if (msg.type !== "token") console.log(`[WS ←] ${msg.type}`, msg.type === "transcript_update" ? msg.text?.slice(0, 60) : msg.type === "transcript" ? msg.text : msg.type === "error" ? msg.message : "");
    switch (msg.type) {

        // ── Phase 1 / 2 / 3: live preview ──────────────────────────────────
        case "transcript_update": {
            const pending = msg.text;
            if (!activeUserEl || !pending) break;

            const bodyEl = activeUserEl.querySelector(".body");

            if (!_liveActive) {
                // Open the live region: clear placeholder, anchor a preview span
                bodyEl.textContent = "";
                _liveSpan = document.createElement("span");
                _liveSpan.className = "preview";
                bodyEl.appendChild(_liveSpan);
                _liveActive = true;
                _liveText   = "";
            }

            if (pending === _liveText) break;  // idempotent

            if (pending.startsWith(_liveText)) {
                // Extension — animate only the newly added tail
                const tail = pending.slice(_liveText.length);
                const span = _liveSpan;
                typer.add(tail, chunk => { span.textContent += chunk; scrollBottom(); });
            } else {
                // Correction — cancel in-flight animation, retype from scratch
                typer.clearQueue();
                _liveSpan.textContent = "";
                const span = _liveSpan;
                typer.add(pending, chunk => { span.textContent += chunk; scrollBottom(); });
            }
            _liveText = pending;
            break;
        }

        // ── Phase 4: finalize ───────────────────────────────────────────────
        case "transcript": {
            const finalText = msg.text;
            typer.flush();   // complete in-flight animation so the span has full text before we inspect it

            if (activeUserEl) {
                const bodyEl = activeUserEl.querySelector(".body");

                if (_liveActive) {
                    if (finalText === _liveText) {
                        // Preview already matches — just un-dim it in place
                        _liveSpan.className = "";
                    } else {
                        // Whisper corrected words — clear preview, retype final
                        bodyEl.textContent = "";
                        typer.add(finalText, chunk => {
                            bodyEl.appendChild(document.createTextNode(chunk));
                            scrollBottom();
                        });
                    }
                } else {
                    // No preview shown (very fast transcription) — write directly
                    bodyEl.textContent = "";
                    typer.add(finalText, chunk => {
                        bodyEl.appendChild(document.createTextNode(chunk));
                        scrollBottom();
                    });
                }
            } else {
                activeUserEl = appendMsg("user", finalText);
            }

            _resetLive();

            if (!activeAgentEl) {
                activeAgentEl = appendMsg("agent", "", true);
                setStatus("Thinking…");
            } else if (activeAgentEl.classList.contains("interrupted")) {
                // Re-activate the dimmed bubble for the incoming response.
                // Clears any partial content left from the interrupted task.
                const body = activeAgentEl.querySelector(".body");
                body.textContent = "";
                body.classList.add("cursor");
                activeAgentEl.classList.remove("interrupted");
                setStatus("Thinking…");
            }
            break;
        }

        case "token": {
            const bodyEl = activeAgentEl?.querySelector(".body");
            if (bodyEl) {
                bodyEl.textContent += msg.content;
                bodyEl.classList.add("cursor");
                scrollBottom();
            }
            break;
        }

        case "feedback":
            appendMsg("feedback", msg.content);
            break;

        case "audio":
            enqueueAudio(msg.content);
            break;

        case "stop_playback":
            // Server says: drop everything still playing / queued. Sent when a
            // new utterance arrives while the previous one is still streaming
            // (barge-in). Mirrors the local stopCurrentAudio() called by VAD.
            stopCurrentAudio();
            break;

        case "done":
            typer.flush();
            _resetLive();
            activeAgentEl?.querySelector(".body").classList.remove("cursor");
            // Remove empty user bubble — happens when VAD triggered on noise but
            // Whisper returned nothing (backend skips transcript and sends done directly).
            if (activeUserEl && !activeUserEl.querySelector(".body").textContent.trim()) {
                activeUserEl.remove();
                console.log("[UI] removed empty user bubble (empty transcript)");
            }
            activeUserEl         = null;
            activeAgentEl        = null;
            turnPcm              = null;
            setStatus(isListening ? "Listening…" : "Ready");
            break;

        case "error":
            setStatus(`Error: ${msg.message}`);
            break;
    }
}

// ── Audio playback ────────────────────────────────────────────────────────────

function enqueueAudio(b64wav) {
    audioQueue.push(b64wav);
    if (!currentSource) _playNextInQueue();
}

let _holdTimer = null;

function _playNextInQueue() {
    clearTimeout(_holdTimer);
    if (audioQueue.length === 0) return;
    const next = turns.nextClip(echoGate.learnerTalking());
    if (next === "cut") {
        console.log("[VAD] barge-in: learner started talking between the agent's sentences");
        audioQueue.length = 0;
        return;
    }
    if (next === "wait") {
        _holdTimer = setTimeout(_playNextInQueue, 100);
        return;
    }
    playBase64Audio(audioQueue.shift());
}

async function playBase64Audio(b64wav) {
    const bytes = Uint8Array.from(atob(b64wav), c => c.charCodeAt(0));
    const ctx   = new AudioContext();
    let decoded;
    try {
        decoded = await ctx.decodeAudioData(bytes.buffer);
    } catch {
        ctx.close();
        _playNextInQueue();
        return;
    }
    const src  = ctx.createBufferSource();
    const gain = ctx.createGain();
    gain.gain.value = currentVolume;
    src.buffer = decoded;
    src.connect(gain).connect(ctx.destination);
    currentSource = { source: src, ctx, gain };
    src.onended = () => { ctx.close(); currentSource = null; _playNextInQueue(); };
    src.start();
    turns.played();
}

function stopCurrentAudio() {
    if (!currentSource) return;
    try { currentSource.source.stop(); } catch {}
    try { currentSource.ctx.close();   } catch {}
    currentSource = null;
    audioQueue.length = 0;
}

// ── Conversation helpers ──────────────────────────────────────────────────────

function appendMsg(role, text, withCursor = false) {
    const div = document.createElement("div");
    div.className = `msg ${role}`;

    const label = document.createElement("div");
    label.className   = "label";
    label.textContent = role === "user" ? "You" : role === "feedback" ? "Feedback" : "Agent";
    div.appendChild(label);

    const body = document.createElement("div");
    body.className   = `body${withCursor ? " cursor" : ""}`;
    body.textContent = text;
    div.appendChild(body);

    conversationEl.appendChild(div);
    scrollBottom();
    return div;
}

function scrollBottom() {
    const last = conversationEl.lastElementChild;
    if (last) last.scrollIntoView({ block: "end", behavior: "instant" });
}

function setStatus(msg) { statusEl.textContent = msg; }

// ── Settings modal ────────────────────────────────────────────────────────────

const modalEl        = document.getElementById("modal-settings");
const btnSettings    = document.getElementById("btn-settings");
const btnModalClose  = document.getElementById("btn-modal-close");
const btnSave        = document.getElementById("btn-save-settings");
const cfgApiKey      = document.getElementById("cfg-api-key");
const cfgGroqKey     = document.getElementById("cfg-groq-key");
const cfgTtsVoice    = document.getElementById("cfg-tts-voice");
const cfgLlmModel    = document.getElementById("cfg-llm-model");
const cfgGroqModel   = document.getElementById("cfg-groq-model");
const ttsVoiceRow    = document.getElementById("tts-voice-row");
const llmModelRow    = document.getElementById("llm-model-row");
const groqModelRow   = document.getElementById("groq-model-row");
const freeLlmRow     = document.getElementById("free-llm-row");

function _openModal() {
    // Populate fields from currentSettings
    cfgApiKey.value  = currentSettings.openai_api_key || "";
    cfgGroqKey.value = currentSettings.groq_api_key   || "";
    document.querySelector(`input[name="stt"][value="${currentSettings.stt}"]`).checked = true;
    document.querySelector(`input[name="tts"][value="${currentSettings.tts}"]`).checked = true;
    document.querySelector(`input[name="llm"][value="${currentSettings.llm}"]`).checked = true;
    cfgTtsVoice.value  = currentSettings.tts_voice  || "alloy";
    cfgLlmModel.value  = currentSettings.llm_model  || "gpt-4o-mini";
    cfgGroqModel.value = currentSettings.groq_model || "openai/gpt-oss-20b";
    _updateSubSettings();
    modalEl.classList.remove("hidden");
    cfgApiKey.focus();
}

function _closeModal() { modalEl.classList.add("hidden"); }

function _updateSubSettings() {
    const ttsOpenAI = document.querySelector('input[name="tts"]:checked')?.value === "openai";
    const llmChoice = document.querySelector('input[name="llm"]:checked')?.value;
    ttsVoiceRow.classList.toggle("hidden", !ttsOpenAI);
    llmModelRow.classList.toggle("hidden",  llmChoice !== "openai");
    groqModelRow.classList.toggle("hidden", llmChoice !== "groq");
    freeLlmRow.classList.toggle("hidden",   llmChoice !== "free");
}

function _saveSettings() {
    const s = {
        openai_api_key: cfgApiKey.value.trim(),
        groq_api_key:   cfgGroqKey.value.trim(),
        stt:        document.querySelector('input[name="stt"]:checked').value,
        tts:        document.querySelector('input[name="tts"]:checked').value,
        tts_voice:  cfgTtsVoice.value,
        llm:        document.querySelector('input[name="llm"]:checked').value,
        llm_model:  cfgLlmModel.value,
        groq_model: cfgGroqModel.value,
    };
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(s));
    currentSettings = s;
    _closeModal();
}

btnSettings.addEventListener("click", _openModal);
btnModalClose.addEventListener("click", _closeModal);
btnSave.addEventListener("click", _saveSettings);

// Close on backdrop click
modalEl.querySelector(".modal-backdrop").addEventListener("click", _closeModal);

// Close on Escape
document.addEventListener("keydown", e => { if (e.key === "Escape") _closeModal(); });

// Show/hide sub-settings when provider radios change
document.querySelectorAll('input[name="tts"], input[name="llm"]')
    .forEach(r => r.addEventListener("change", _updateSubSettings));
