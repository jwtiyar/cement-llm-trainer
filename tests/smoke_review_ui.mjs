import { createRequire } from "node:module";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

const require = createRequire("/home/jwty/My-projects-Vibe/VetDrugs-TS/package.json");
const { chromium } = require("playwright");

const baseUrl = process.env.REVIEW_UI_URL || "http://127.0.0.1:8799";
const outShot = process.env.REVIEW_UI_SHOT || "/tmp/review_ui_verify.png";

const browser = await chromium.launch({
  executablePath: "/usr/bin/chromium",
  headless: true,
});

try {
  const page = await browser.newPage({ viewport: { width: 1360, height: 900 } });
  await page.goto(baseUrl, { waitUntil: "networkidle" });

  // 1. Verify trace loaded
  const firstId = await page.locator("#trace-id").textContent();
  assert.ok(firstId && firstId.startsWith("eval_"), `Unexpected trace id: ${firstId}`);
  await page.screenshot({ path: outShot, fullPage: false });

  // 2. Click Pass on trace 1
  await page.click("#pass-btn");
  await page.waitForTimeout(200);
  assert.equal((await page.locator("#current-label-pill").textContent()).trim(), "PASS");

  // 3. Navigate forward, Fail with note
  await page.click("#next-btn");
  const secondId = await page.locator("#trace-id").textContent();
  assert.notEqual(secondId, firstId);
  await page.click("#fail-btn");
  await page.fill("#note-input", "Wrong LSF arithmetic");
  await page.waitForTimeout(450);

  // 4. Keyboard shortcut next + Defer (D)
  await page.locator("#note-input").blur();
  await page.keyboard.press("ArrowRight");
  const thirdId = await page.locator("#trace-id").textContent();
  assert.notEqual(thirdId, secondId);
  await page.keyboard.press("d");
  await page.waitForTimeout(200);
  assert.equal((await page.locator("#current-label-pill").textContent()).trim(), "DEFER");

  // 5. Expand collapsed system prompt
  await page.click("#system-details summary");
  const sysText = await page.locator("#system-content").textContent();
  assert.ok(sysText.includes("senior cement plant chemist"));

  // 6. Reload and verify persistence
  await page.reload({ waitUntil: "networkidle" });
  assert.equal((await page.locator("#current-label-pill").textContent()).trim(), "PASS");
  await page.click("#next-btn");
  assert.equal((await page.locator("#current-label-pill").textContent()).trim(), "FAIL");
  assert.equal(await page.locator("#note-input").inputValue(), "Wrong LSF arithmetic");
  await page.keyboard.press("ArrowRight");
  assert.equal((await page.locator("#current-label-pill").textContent()).trim(), "DEFER");

  console.log("PLAYWRIGHT REVIEW UI TEST PASSED:", { firstId, secondId, thirdId });
} finally {
  await browser.close();
}
