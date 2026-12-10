/**
 * One spoken turn, the way a learner does it: press the mic button, say a
 * sentence with a mistake, and get a transcript, a spoken reply and a correction.
 */
const { test, expect } = require("@playwright/test");
const { fakeMicArgs } = require("../speech");
const { PAST_TENSE_MISTAKE } = require("../sentences");
const { watchApp, waitForDone } = require("./helpers");

// The fake mic is a launch flag, so it is per file (Playwright starts a browser per launchOptions).
test.use({
    launchOptions: {
        args: ["--autoplay-policy=no-user-gesture-required", ...fakeMicArgs(PAST_TENSE_MISTAKE)],
    },
});

test.describe("spoken turn", () => {
    test("learner speaks a sentence with a mistake → transcript, spoken reply, correction", async ({ page }) => {
        const messages = await watchApp(page);
        await page.goto("/");

        await page.getByRole("button", { name: "Start listening" }).click();
        await expect(page.locator("#status")).toHaveText("Listening…", { timeout: 10_000 });

        // What Whisper heard, in the learner's bubble.
        const user = page.locator(".msg.user .body");
        await expect(user).toHaveCount(1);
        await expect(user).toContainText(/go to the park yesterday/i);

        // The agent answers in text...
        const agent = page.locator(".msg.agent .body");
        await expect(agent).toHaveCount(1);
        await expect(agent).toHaveText(/\w+\s+\w+/);

        // ...and corrects the tense. Recall on this mistake is an eval number;
        // here it proves the GRAMMAR marker travels all the way to its own bubble.
        const feedback = page.locator(".msg.feedback .body");
        await expect(feedback).toHaveCount(1);
        await expect(feedback).toContainText(/went/i);

        const done = await waitForDone(messages);
        expect(messages.filter(m => m.type === "error"), "server errors").toEqual([]);

        // No marker text leaks into the reply bubble.
        await expect(agent).not.toContainText("GRAMMAR");

        // ...and speaks: audio arrived and the browser started playing it.
        expect(messages.filter(m => m.type === "audio").length).toBeGreaterThan(0);
        await expect.poll(() => page.evaluate(() => window.__e2e.played)).toBeGreaterThan(0);

        // Back to listening for the next turn; the cursor is gone.
        await expect(page.locator("#status")).toHaveText("Listening…");
        await expect(agent).not.toHaveClass(/cursor/);

        // The server's timeline, for a rough look at latency in the report.
        if (done.timeline) {
            test.info().annotations.push({ type: "timeline", description: JSON.stringify(done.timeline) });
            console.log("timeline", done.timeline);
        }
    });
});
