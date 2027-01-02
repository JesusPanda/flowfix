import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { EXTENSION_ORIGIN, out, startAll } from "./harness.mjs";

// Without arguments, runs every group at once in its own process. `node e2e/run.mjs slate general` runs those groups here.
const GROUPS = [["textarea", "input"], ["react", "plain"], ["shadow", "general"], ["lexical", "prosemirror"], ["slate", "quill"], ["draft", "update"]];
if (process.argv.length < 3) {
  const runs = GROUPS.map(
    (group, shard) =>
      new Promise((resolve) => {
        const child = spawn(process.execPath, [fileURLToPath(import.meta.url), ...group], { env: { ...process.env, SHARD: String(shard) } });
        let output = "";
        child.stdout.on("data", (chunk) => (output += chunk));
        child.stderr.on("data", (chunk) => (output += chunk));
        child.on("close", (code) => {
          console.log(`--- ${group.join(", ")}\n${output}`);
          resolve(code);
        });
      }),
  );
  process.exit((await Promise.all(runs)).some(Boolean) ? 1 : 0);
}
const groups = process.argv.slice(2);

const { browser, daemon, url, stop } = await startAll();
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
let failures = 0;
let passed = 0;

async function test(name, body) {
  const context = await browser.newPage();
  const errors = [];
  context.on("pageerror", (e) => errors.push(e.message));
  context.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  try {
    await body(context);
    assert.deepEqual(errors, [], "page errors");
    passed++;
    console.log(`ok   ${name}`);
  } catch (error) {
    failures++;
    console.log(`FAIL ${name}\n     ${String(error.message).replaceAll("\n", "\n     ")}`);
  } finally {
    if (!context.isClosed()) await context.close();
  }
}

async function open(page, editor) {
  await page.goto(`${url}/?editor=${editor}`);
  await page.bringToFront();
  await sleep(250);
  const box = await (await page.evaluateHandle(() => window.editorElement?.() ?? document.getElementById("editor"))).boundingBox();
  await page.mouse.click(box.x + 20, box.y + Math.min(12, box.height / 2));
  await sleep(100);
}
const model = (page) => page.evaluate(() => window.model());
const type = (page, text) => page.keyboard.type(text, { delay: 45 });
async function expectText(page, expected) {
  for (let i = 0; i < 20 && (await model(page)) !== expected; i++) await sleep(50);
  assert.equal(await model(page), expected);
}
async function press(page, key, modifier) {
  if (modifier) await page.keyboard.down(modifier);
  await page.keyboard.press(key);
  if (modifier) await page.keyboard.up(modifier);
}
const feedback = () => daemon.requests.filter((r) => r.path === "/feedback").map((r) => r.body);

const singleLine = new Set(["input"]);
for (const editor of groups.filter((g) => !["general", "update"].includes(g) && g !== "real")) {
  await test(`${editor}: fixes a typo at the space and keeps the caret`, async (page) => {
    await open(page, editor);
    await type(page, "I saw teh ");
    await expectText(page, "I saw the ");
    await sleep(200);
    await type(page, "cat");
    await expectText(page, "I saw the cat");
  });
  await test(`${editor}: fixes a real word once its right context exists`, async (page) => {
    await open(page, editor);
    await type(page, "I wrote a world document ");
    await expectText(page, "I wrote a word document ");
    await type(page, "today");
    await expectText(page, "I wrote a word document today");
  });
  await test(`${editor}: Backspace takes the fix back and typing goes on`, async (page) => {
    await open(page, editor);
    daemon.requests.length = 0;
    await type(page, "so teh ");
    await expectText(page, "so the ");
    await sleep(300);
    await press(page, "Backspace");
    await expectText(page, "so teh ");
    await sleep(100);
    await type(page, "end ");
    await expectText(page, "so teh end ");
    assert.deepEqual(feedback(), [{ typed: "teh", suggested: "the", accepted: false, error_type: "non_word" }]);
    // The test is over, so allow the word again for the next one.
    await resetSettings();
  });
  await test(`${editor}: Ctrl+Z takes the fix back`, async (page) => {
    await open(page, editor);
    daemon.requests.length = 0;
    await type(page, "so teh ");
    await expectText(page, "so the ");
    await sleep(700);
    await press(page, "z", "Control");
    await sleep(200);
    const text = await model(page);
    assert.ok(!text.includes("the"), `still has the fix: ${JSON.stringify(text)}`);
    console.log(`     after undo: ${JSON.stringify(text)}, feedback sent: ${feedback().length}`);
    await resetSettings();
  });
  await test(`${editor}: fast typing over a slow daemon never garbles the text`, async (page) => {
    await open(page, editor);
    daemon.delay = 70;
    await page.keyboard.type("we saw teh cat and teh dog becuase teh door was open ", { delay: 18 });
    daemon.delay = 5;
    await sleep(700);
    const text = (await model(page)).replace(/\bteh\b/g, "the").replace("becuase", "because");
    assert.equal(text, "we saw the cat and the dog because the door was open ");
    await type(page, "end");
    assert.ok((await model(page)).endsWith("open end"));
  });
  if (!singleLine.has(editor)) {
    await test(`${editor}: Enter checks the finished line`, async (page) => {
      await open(page, editor);
      await type(page, "first line teh");
      await press(page, "Enter");
      await expectText(page, "first line the\n");
      await sleep(100);
      await type(page, "next");
      await expectText(page, "first line the\nnext");
    });
  }
}

async function worker() {
  const target = await browser.waitForTarget((t) => t.type() === "service_worker" && t.url().startsWith(EXTENSION_ORIGIN));
  return target.worker();
}
async function resetSettings() {
  await (await worker()).evaluate(() => chrome.storage.local.clear());
  await sleep(50);
}

if (groups.includes("general")) {
await test("password field: nothing is sent", async (page) => {
  await open(page, "input");
  await page.evaluate(() => (document.getElementById("editor").type = "password"));
  await sleep(50);
  daemon.requests.length = 0;
  await type(page, "teh secret ");
  await sleep(300);
  await page.evaluate(() => (document.getElementById("editor").type = "text"));
  await type(page, "teh ");
  await sleep(300);
  assert.equal(await model(page), "teh secret teh ");
  assert.deepEqual(daemon.requests.filter((r) => r.path.startsWith("/correct")), []);
});

await test("requests carry only the extension's origin", async (page) => {
  daemon.requests.length = 0;
  await open(page, "textarea");
  await type(page, "I saw teh ");
  await expectText(page, "I saw the ");
  const popup = await browser.newPage();
  await popup.goto(`${EXTENSION_ORIGIN}/popup.html`);
  await sleep(500);
  await popup.close();
  const seen = new Set(daemon.requests.map((r) => `${r.method} ${r.path} origin=${r.headers.origin} type=${r.headers["content-type"]} site=${r.headers["sec-fetch-site"]} mode=${r.headers["sec-fetch-mode"]}`));
  for (const line of seen) console.log(`     ${line}`);
  for (const { method, headers } of daemon.requests) {
    if (method === "POST") assert.equal(headers.origin, EXTENSION_ORIGIN);
    else assert.equal(headers.origin, undefined);
  }
});

await test("works again after Chrome stops the service worker", async (page) => {
  await open(page, "textarea");
  await (await worker()).close();
  await sleep(200);
  await type(page, "I saw teh ");
  await expectText(page, "I saw the ");
});

await test("shows the fix as an inline highlight without moving the page", async (page) => {
  await open(page, "plain");
  const layout = () => page.evaluate(() => JSON.stringify([document.getElementById("editor").getBoundingClientRect(), document.documentElement.scrollHeight]));
  await type(page, "I saw teh");
  const before = await layout();
  await type(page, " ");
  await expectText(page, "I saw the ");
  await sleep(150);
  assert.equal(await layout(), before);
  assert.equal(await page.evaluate(() => document.querySelectorAll("flowfix-notice").length), 0);
  assert.equal(await page.evaluate(() => document.querySelectorAll("flowfix-highlight").length), 1);
  await page.screenshot({ path: join(out, "highlight-rich.png"), clip: { x: 0, y: 0, width: 800, height: 80 } });
  // Backspace undo clears the highlight immediately.
  await page.keyboard.press("Backspace");
  await expectText(page, "I saw teh ");
  assert.equal(await page.evaluate(() => document.querySelectorAll("flowfix-highlight").length), 0);
  await resetSettings();

  // Also highlights inline inside plain textareas without any side popup.
  await open(page, "textarea");
  await type(page, "I saw teh ");
  await expectText(page, "I saw the ");
  await sleep(150);
  assert.equal(await page.evaluate(() => document.querySelectorAll("flowfix-notice").length), 0);
  assert.equal(await page.evaluate(() => document.querySelectorAll("flowfix-highlight").length), 1);
  await page.screenshot({ path: join(out, "highlight-textarea.png"), clip: { x: 0, y: 0, width: 800, height: 140 } });
});

await test("popup shows the daemon and changes settings", async (page) => {
  await page.setViewport({ width: 320, height: 700, deviceScaleFactor: 2 });
  for (const scheme of ["light", "dark"]) {
    await page.emulateMediaFeatures([{ name: "prefers-color-scheme", value: scheme }]);
    await page.goto(`${EXTENSION_ORIGIN}/popup.html`);
    await page.waitForFunction(() => document.body.dataset.state === "online");
    await page.screenshot({ path: join(out, `popup-${scheme}.png`), fullPage: true });
  }
  assert.match(await page.$eval("#details", (e) => e.textContent), /^two-tower · cuda:0/);
  await page.click("#fixRealWords");
  await sleep(100);
  const { settings } = await (await worker()).evaluate(() => chrome.storage.local.get("settings"));
  assert.equal(settings.fixRealWords, false);
  await resetSettings();
});

await test("the popup switches models and follows the download when reopened", async (page) => {
  await page.setViewport({ width: 320, height: 700, deviceScaleFactor: 2 });
  const note = (text) => page.waitForFunction((t) => document.getElementById("modelNote").textContent.includes(t), { timeout: 5000 }, text);
  await page.goto(`${EXTENSION_ORIGIN}/popup.html`);
  await note("Installed & active");
  await page.select("#modelTier", "large");
  await note("Downloads about 250 MB");
  await page.screenshot({ path: join(out, "popup-model.png"), fullPage: true });
  await page.click("#switchModel");
  await note("Downloading large…");
  await page.reload();
  await note("Downloading large…");
  await page.screenshot({ path: join(out, "popup-model-busy.png"), fullPage: true });
  await note("Now using Large. Freed 65 MB");
  assert.equal(await page.$eval("#modelTier", (e) => e.value), "large");
  const posts = daemon.requests.filter((r) => r.path === "/models/select");
  assert.deepEqual(posts.map((r) => [r.body, r.headers.origin]), [[{ tier: "large", delete_others: true }, EXTENSION_ORIGIN]]);
});

await test("pausing a site from the popup stops corrections in its open tabs", async (page) => {
  await open(page, "textarea");
  const popup = await browser.newPage();
  // Opened as a tab, the popup would see itself as the active page.
  await popup.evaluateOnNewDocument((site) => (chrome.tabs.query = async () => [{ url: site }]), url);
  await popup.goto(`${EXTENSION_ORIGIN}/popup.html`);
  await popup.waitForFunction(() => document.getElementById("siteName").textContent === "Fix typos on localhost");
  const toggle = async (expected) => {
    await popup.bringToFront();
    await popup.click("#siteOn");
    await sleep(150);
    await page.bringToFront();
    await type(page, "teh ");
    await expectText(page, expected);
    await sleep(200);
    await expectText(page, expected);
  };
  await toggle("teh ");
  await toggle("teh the ");
  await popup.close();
  await resetSettings();
});

await test("a daemon that refuses the origin is reported as blocked", async (page) => {
  daemon.allowed = "app://obsidian.md";
  await page.goto(`${EXTENSION_ORIGIN}/popup.html`);
  await sleep(300);
  // An already synced daemon is only asked again once a correction has been refused.
  await open(page, "textarea");
  await type(page, "teh ");
  await sleep(200);
  await page.goto(`${EXTENSION_ORIGIN}/popup.html`);
  await page.waitForFunction(() => document.body.dataset.state === "blocked", { timeout: 3000 });
  await page.setViewport({ width: 320, height: 700, deviceScaleFactor: 2 });
  await page.screenshot({ path: join(out, "popup-blocked.png"), fullPage: true });
  daemon.allowed = EXTENSION_ORIGIN;
  await page.waitForFunction(() => document.body.dataset.state === "online", { timeout: 5000 });
});
}

if (groups.includes("update")) {
await test("the popup updates the model without touching the UI", async (page) => {
  await page.setViewport({ width: 320, height: 700, deviceScaleFactor: 2 });
  daemon.requests.length = 0;
  daemon.latest.models = "models-v2";
  const status = (text) => page.waitForFunction((t) => document.getElementById("updateModelStatus").textContent.includes(t), { timeout: 6000 }, text);
  await page.goto(`${EXTENSION_ORIGIN}/popup.html`);
  await status("Update available: models-v2");
  await page.screenshot({ path: join(out, "popup-update.png"), fullPage: true });
  assert.equal(await page.$eval("#updateUI", (e) => e.hidden), true);
  await page.click("#updateModel");
  await status("Downloading models-v2…");
  await page.screenshot({ path: join(out, "popup-update-busy.png"), fullPage: true });
  await status("models-v2 (up to date)");
  assert.deepEqual(daemon.requests.filter((r) => r.method === "POST" && /install|select/.test(r.path)).map((r) => r.body), [{ target: "model" }]);
});

await test("the popup says so when the daemon updated another folder", async (page) => {
  daemon.latest.ui = daemon.nextUi;
  daemon.wrongFolder = true;
  await page.setViewport({ width: 320, height: 700, deviceScaleFactor: 2 });
  await page.goto(`${EXTENSION_ORIGIN}/popup.html`);
  await page.waitForFunction(() => document.getElementById("updateUIStatus").textContent.includes("Chrome runs FlowFix from another folder"), { timeout: 6000 });
  await page.screenshot({ path: join(out, "popup-wrong-folder.png"), fullPage: true });
  await page.click("#updateUI");
  await sleep(500);
  assert.equal(await page.$eval("#updateUIStatus", (e) => e.textContent.includes("another folder")), true);
  assert.ok(!page.isClosed(), "did not restart for nothing");
  daemon.wrongFolder = false;
});

// Last, because it restarts the extension under every open page.
await test("a new UI installs itself once, and the extension restarts with it", async (page) => {
  const before = await browser.newPage();
  await open(before, "textarea");
  await type(before, "I saw teh ");
  await expectText(before, "I saw the ");
  daemon.requests.length = 0;
  daemon.latest.ui = daemon.nextUi;
  const installs = () => daemon.requests.filter((r) => r.path === "/updates/install").map((r) => r.body);
  await page.goto(`${EXTENSION_ORIGIN}/popup.html`);
  await page.bringToFront();
  // The worker does not repeat an install that failed by itself, but a click does.
  await page.waitForSelector("#updateUI:not([hidden]):not([disabled])", { timeout: 5000 });
  await page.click("#updateUI");
  // The new worker reports its new version without being asked.
  for (let i = 0; i < 50 && !daemon.requests.some((r) => r.path.includes(`client_version=${daemon.nextUi}`)); i++) await sleep(100);
  assert.ok(page.isClosed(), "Chrome closes the pages of an extension that restarts");
  assert.ok(daemon.requests.some((r) => r.path.includes(`client_version=${daemon.nextUi}`)), "restarted with the new version");
  assert.deepEqual(installs(), [{ target: "ui_chrome" }]);
  const popup = await browser.newPage();
  await popup.goto(`${EXTENSION_ORIGIN}/popup.html`);
  await popup.waitForFunction((v) => document.getElementById("updateUIStatus").textContent === `v${v} (up to date)`, { timeout: 5000 }, daemon.nextUi);
  await popup.close();
  const editor = await browser.newPage();
  await open(editor, "textarea");
  await type(editor, "I saw teh ");
  await expectText(editor, "I saw the ");
  await editor.close();
  await before.bringToFront();
  await sleep(300);
  await type(before, "and teh ");
  await expectText(before, "I saw the and the ");
  await before.close();
  assert.deepEqual(installs(), [{ target: "ui_chrome" }]);
});
}

// Against engine/daemon.py: DAEMON_PORT=18800 node e2e/run.mjs real
if (groups.includes("real")) {
  await test("the real daemon accepts the extension and fixes text", async (page) => {
    await open(page, "slate");
    await type(page, "I saw teh cat and it was definately hers. ");
    await sleep(600);
    console.log(`     ${JSON.stringify(await model(page))}`);
    await type(page, "Then I wrote a world document for my class ");
    await sleep(600);
    console.log(`     ${JSON.stringify(await model(page))}`);
    assert.match(await model(page), /^I saw the cat and it was definitely hers\./);
    const popup = await browser.newPage();
    await popup.goto(`${EXTENSION_ORIGIN}/popup.html`);
    await popup.waitForFunction(() => document.body.dataset.state === "online");
    console.log(`     ${await popup.$eval("#details", (e) => e.textContent)}, ${await popup.$eval("#fixCount", (e) => e.textContent)}`);
    await popup.close();
  });
  await test("typing stays quick in a very long document", async (page) => {
    await open(page, "plain");
    await page.evaluate(() => {
      const el = document.getElementById("editor");
      el.innerHTML = "<p>Some words that make up a paragraph here.</p>".repeat(3000) + "<p><br></p>";
      getSelection().collapse(el.lastElementChild, 0);
      window.long = [];
      new PerformanceObserver((list) => window.long.push(...list.getEntries().map((e) => Math.round(e.duration)))).observe({ type: "longtask" });
    });
    await type(page, "I saw teh cat over there today ");
    const long = await page.evaluate(() => window.long);
    console.log(`     tasks over 50 ms while typing in 126,000 characters: ${JSON.stringify(long)}`);
  });
}

await stop();
console.log(`\n${passed} passed, ${failures} failed`);
process.exit(failures ? 1 : 0);
