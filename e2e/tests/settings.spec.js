/** Settings a learner saves are still there after a reload (they live in localStorage). */
const { test, expect } = require("@playwright/test");

test("saved provider settings survive a reload", async ({ page }) => {
    await page.goto("/");
    await page.getByRole("button", { name: "Open settings" }).click();
    const dialog = page.getByRole("dialog", { name: "Settings" });
    await expect(dialog).toBeVisible();

    await dialog.getByRole("radio", { name: "Groq" }).check();
    await expect(dialog.locator("#groq-model-row")).toBeVisible();
    await dialog.locator("#cfg-groq-model").selectOption("openai/gpt-oss-120b");
    await dialog.getByRole("button", { name: "Save" }).click();
    await expect(dialog).toBeHidden();

    await page.reload();
    await page.getByRole("button", { name: "Open settings" }).click();
    await expect(dialog.getByRole("radio", { name: "Groq" })).toBeChecked();
    await expect(dialog.locator("#cfg-groq-model")).toHaveValue("openai/gpt-oss-120b");
    await expect(dialog.locator("#llm-model-row")).toBeHidden();
});
