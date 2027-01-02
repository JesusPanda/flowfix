import { cp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import http from "node:http";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import esbuild from "esbuild";
import puppeteer from "puppeteer-core";

const here = fileURLToPath(new URL(".", import.meta.url));
/** Shards run at the same time, each with its own browser, daemon and output folder. */
const shard = Number(process.env.SHARD ?? 0);
export const out = join(here, ".out", String(shard));
/** Not 8765, so a running daemon neither gets in the way nor learns from the tests. */
const DAEMON_PORT = Number(process.env.DAEMON_PORT ?? 18765 + shard);
export const EXTENSION_ORIGIN = "chrome-extension://edoihophemphcpaplfnflimocdnfmjom";

const CHROME = [
  process.env.CHROME_PATH,
  "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/usr/bin/google-chrome",
  "/usr/bin/chromium",
].find((path) => path && existsSync(path));

/** A copy of dist/ that differs only in the port. */
async function prepareExtension() {
  const dir = join(out, "extension");
  await rm(out, { recursive: true, force: true });
  await cp(join(here, "../dist"), dir, { recursive: true });
  for (const file of ["manifest.json", "background.js"]) {
    const source = await readFile(join(dir, file), "utf8");
    if (!source.includes(":8765")) throw new Error(`${file} does not mention port 8765`);
    await writeFile(join(dir, file), source.replaceAll(":8765", `:${DAEMON_PORT}`));
  }
  return dir;
}

async function startPages() {
  const react18 = { react: "react18", "react-dom": "react-dom18" };
  const common = { bundle: true, outdir: join(out, "pages"), define: { "process.env.NODE_ENV": '"production"', global: "window" } };
  await esbuild.build({ ...common, absWorkingDir: here, entryPoints: ["editors.jsx"] });
  await esbuild.build({ ...common, absWorkingDir: here, entryPoints: ["draft.jsx"], alias: react18 });
  await mkdir(join(out, "pages"), { recursive: true });
  const server = http.createServer(async (request, response) => {
    const url = new URL(request.url, "http://localhost");
    if (url.pathname.endsWith(".js")) {
      response.setHeader("content-type", "text/javascript");
      return response.end(await readFile(join(out, "pages", url.pathname)));
    }
    const script = url.searchParams.get("editor") === "draft" ? "draft.js" : "editors.js";
    response.setHeader("content-type", "text/html; charset=utf-8");
    // As strict as large sites are, so injected styles or page-side requests would show up as failures.
    response.setHeader("content-security-policy", "default-src 'self'; style-src 'self'; connect-src 'self'");
    response.end(`<!doctype html><title>e2e</title><main id="root"></main><script src="/${script}"></script>`);
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  return { server, url: `http://localhost:${server.address().port}` };
}

/** Behaves like engine/daemon.py, with a fixed vocabulary and the extension's origin allowed. */
async function startDaemon() {
  // Set DAEMON_PORT to test against a real daemon that is already running there.
  if (process.env.DAEMON_PORT) return { requests: [], server: http.createServer() };
  const currentUi = JSON.parse(await readFile(join(here, "../dist/manifest.json"), "utf8")).version;
  const parts = currentUi.split(".").map(Number);
  const nextUi = `${parts[0] ?? 0}.${parts[1] ?? 1}.${(parts[2] ?? 0) + 1}`;
  const daemon = { requests: [], allowed: EXTENSION_ORIGIN, delay: 5, models: { active: "medium", status: "ok", progress: "", freed_mb: 0 }, modelVersion: "models-v1", currentUi, nextUi, latest: { ui: currentUi, models: "models-v1" }, wrongFolder: false };
  const update = (channel, current, latest) => ({ channel, current_version: current, latest_version: latest, latest_tag: channel === "ui" ? `v${latest}` : latest, update_available: current !== latest, published_at: null, release_notes: "" });
  const tier = (id, params_m, disk_mb) => {
    const active = id === daemon.models.active;
    return { id, label: id, params_m, disk_mb, vram_mb: disk_mb, installed: active, active, description: `About ${id}` };
  };
  const switchTo = async (id) => {
    const step = (ms, change) => new Promise((resolve) => setTimeout(() => resolve(Object.assign(daemon.models, change)), ms));
    await step(1500, { status: "loading", progress: "Loading…" });
    await step(900, { status: "ok", progress: "", active: id, freed_mb: 64.8 });
  };
  const decide = (word, after, mode) => {
    const nonWord = { teh: "the", Teh: "The", becuase: "because" }[word];
    if (nonWord) return { action: "replace", replacement: nonWord, confidence: 0.99, error_type: "non_word", reason: "non_word:test" };
    if (word === "world" && mode !== "space" && /^\s*document/.test(after)) {
      return { action: "replace", replacement: "word", confidence: 0.98, error_type: "real_word", reason: "real_word:test" };
    }
    return { action: "keep", confidence: 1, reason: "known_word" };
  };
  const server = http.createServer(async (request, response) => {
    let raw = "";
    for await (const chunk of request) raw += chunk;
    const body = raw ? JSON.parse(raw) : null;
    daemon.requests.push({ method: request.method, path: request.url, headers: request.headers, body });
    const reply = (status, json) => {
      response.writeHead(status, { "content-type": "application/json" });
      response.end(JSON.stringify(json));
    };
    const { origin, host } = request.headers;
    if (host !== `127.0.0.1:${DAEMON_PORT}` || (origin && origin !== daemon.allowed)) return reply(403, { detail: "forbidden" });
    await new Promise((resolve) => setTimeout(resolve, daemon.delay));
    if (request.url === "/health") {
      return reply(200, { status: "ok", model: "C:\\flowfix\\checkpoints\\two-tower", device: "cuda:0", vram_mb: 812, ready: true, version: "0.1.0", protocol: 1, instance_id: "e2e" });
    }
    if (request.url === "/models") {
      const { active, ...rest } = daemon.models;
      return reply(200, { active_tier: active, ...rest, tiers: [tier("small", 17.3, 35), tier("medium", 32.5, 65), tier("large", 125.2, 250)] });
    }
    if (request.url === "/models/select") {
      Object.assign(daemon.models, { status: "downloading", progress: `Downloading ${body.tier}…` });
      void switchTo(body.tier);
      return reply(202, { ok: true, active_tier: daemon.models.active, status: "downloading", progress: daemon.models.progress });
    }
    const { pathname, searchParams } = new URL(request.url, "http://daemon");
    if (pathname === "/updates") {
      return reply(200, {
        checked_at: new Date().toISOString(),
        ui: update("ui", searchParams.get("client_version"), daemon.latest.ui),
        models: { ...update("models", daemon.modelVersion, daemon.latest.models), active_tier: daemon.models.active },
      });
    }
    if (request.url === "/updates/install" && body.target === "model") {
      Object.assign(daemon.models, { status: "downloading", progress: `Downloading ${daemon.latest.models}…` });
      void switchTo(daemon.models.active).then(() => (daemon.modelVersion = daemon.latest.models));
      return reply(202, { ok: true, active_tier: daemon.models.active, status: "downloading", progress: daemon.models.progress });
    }
    if (request.url === "/updates/install" && body.target === "ui_chrome") {
      const manifest = join(out, "extension", "manifest.json");
      if (!daemon.wrongFolder) await writeFile(manifest, (await readFile(manifest, "utf8")).replace(/"version": "[^"]+"/, `"version": "${daemon.latest.ui}"`));
      return reply(200, { ok: true, target: "ui_chrome", tag: `v${daemon.latest.ui}`, version: daemon.latest.ui, reload_required: true, dist_dir: "/daemon/chrome-extension/dist" });
    }
    if (request.url === "/correct") {
      return reply(200, { doc_version: body.doc_version, latency_ms: 1, ...decide(body.target_word, body.text_after, "space") });
    }
    if (request.url === "/correct-batch") {
      const results = body.words.map((w, i) => {
        const after = w.gap_after + body.words.slice(i + 1).map((n) => n.word + n.gap_after).join("") + body.text_after;
        return { id: w.id, ...decide(w.word, after, body.mode) };
      });
      return reply(200, { doc_version: body.doc_version, latency_ms: 1, results });
    }
    reply(200, { ok: true, accepted: 0, kind: "test" });
  });
  await new Promise((resolve) => server.listen(DAEMON_PORT, "127.0.0.1", resolve));
  return Object.assign(daemon, { server });
}

export async function startAll() {
  if (!CHROME) throw new Error("Chrome not found. Set CHROME_PATH.");
  const extension = await prepareExtension();
  const [pages, daemon] = [await startPages(), await startDaemon()];
  const browser = await puppeteer.launch({ executablePath: CHROME, pipe: true, enableExtensions: [extension], headless: !process.env.HEADED });
  // As for everybody who loads an unpacked extension. Without it, Chrome disables the extension when it reloads.
  const settings = await browser.newPage();
  await settings.goto("chrome://extensions");
  await settings.evaluate(() => chrome.developerPrivate.updateProfileConfiguration({ inDeveloperMode: true }));
  await settings.close();
  const stop = async () => {
    await browser.close();
    pages.server.close();
    daemon.server.closeAllConnections();
    daemon.server.close();
  };
  return { browser, daemon, url: pages.url, stop };
}
