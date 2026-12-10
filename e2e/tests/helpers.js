/**
 * What a test can see besides the page: the server's WebSocket messages and
 * whether the browser actually started playing the agent's audio.
 */
const { expect } = require("@playwright/test");

/** Call before page.goto(). Returns the list of server→browser messages, filled live. */
async function watchApp(page) {
    // Count playback starts: the agent "spoke" only if a buffer source was started.
    await page.addInitScript(() => {
        window.__e2e = { played: 0 };
        const start = AudioBufferSourceNode.prototype.start;
        AudioBufferSourceNode.prototype.start = function (...args) {
            window.__e2e.played += 1;
            return start.apply(this, args);
        };
    });
    // E2E_LLM=free (or groq / openai) tests another provider than local Ollama.
    if (process.env.E2E_LLM) {
        await page.addInitScript(llm => {
            localStorage.setItem("voice_agent_settings", JSON.stringify({ llm }));
        }, process.env.E2E_LLM);
    }

    const messages = [];
    page.on("websocket", ws => {
        if (!ws.url().endsWith("/ws")) return;
        ws.on("framereceived", ({ payload }) => {
            if (typeof payload === "string") messages.push(JSON.parse(payload));
        });
    });
    return messages;
}

/** Wait until the server finishes a turn; returns its `done` message. */
async function waitForDone(messages, timeout = 90_000) {
    await expect.poll(() => messages.some(m => m.type === "done"), { timeout, message: "server sent done" }).toBe(true);
    return messages.find(m => m.type === "done");
}

module.exports = { watchApp, waitForDone };
