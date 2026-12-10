// End-to-end tests: a real Chromium drives the real stack (.\dev.ps1 up, then .\dev.ps1 e2e).
// Nothing is faked except the microphone, which plays a synthesized sentence (speech.js).
const { defineConfig } = require("@playwright/test");

module.exports = defineConfig({
    testDir: "./tests",
    globalSetup: "./global-setup.js",
    // Real Whisper + LLM + TTS; the first turn may also load a model.
    timeout: 120_000,
    expect: { timeout: 60_000 },
    // One stack, one GPU: turns from parallel browsers would only slow each other down.
    workers: 1,
    fullyParallel: false,
    retries: 0,
    reporter: [["list"], ["html", { open: "never" }]],
    use: {
        baseURL: process.env.E2E_BASE_URL || "http://localhost:3000",
        browserName: "chromium",
        headless: !process.env.E2E_HEADED,
        permissions: ["microphone"],
        launchOptions: {
            // Headless has no user gesture for the playback AudioContexts.
            args: ["--autoplay-policy=no-user-gesture-required"],
        },
        trace: "retain-on-failure",
        screenshot: "only-on-failure",
        video: "retain-on-failure",
    },
});
