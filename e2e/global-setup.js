/**
 * Runs once before the tests: the stack must be up and healthy, and every
 * fake-mic sentence must exist as a WAV file.
 */
const { ensureSpeech } = require("./speech");
const SENTENCES = require("./sentences");

const BACKEND_URL = process.env.E2E_BACKEND_URL || "http://localhost:8080";

module.exports = async function globalSetup(config) {
    const baseURL = config.projects[0].use.baseURL;
    for (const url of [baseURL, `${BACKEND_URL}/health`]) {
        try {
            const res = await fetch(url);
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            if (url.endsWith("/health")) {
                const health = await res.json();
                const down = Object.entries(health.services).filter(([, ok]) => !ok).map(([name]) => name);
                // Local-model checks only matter when the test uses the local model.
                const needed = down.filter(n => process.env.E2E_LLM ? !["ollama", "model_loaded"].includes(n) : true);
                if (needed.length) throw new Error(`not ready: ${needed.join(", ")}`);
            }
        } catch (err) {
            throw new Error(`E2E needs the running stack (.\dev.ps1 up). ${url}: ${err.message}`);
        }
    }
    for (const text of Object.values(SENTENCES)) await ensureSpeech(text);
};
