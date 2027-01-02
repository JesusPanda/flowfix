// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import FlowFixPlugin from "../src/main";
import { normalizeSettings } from "../src/config";
import { ModelSwitcher } from "../src/models";
import type { ModelsResponse, UpdatesResponse } from "../src/protocol";
import { CHECK_INTERVAL_MS, daemonStatus, readInstall, readUpdates, UpdateController, type Attempts, type Channel, type InstallOutcome } from "../src/updates";
import * as stub from "./obsidian-stub";

function found(ui = "0.1.0", models = "models-v1", running = "models-v1"): UpdatesResponse {
  const rest = { published_at: null, release_notes: "" };
  return {
    checked_at: "2026-12-28T17:25:00Z",
    ui: { channel: "ui", current_version: "0.1.0", latest_version: ui, latest_tag: `v${ui}`, update_available: ui !== "0.1.0", ...rest },
    models: { channel: "models", active_tier: "medium", current_version: running, latest_version: models, latest_tag: models, update_available: models !== running, ...rest },
  };
}
const modelState = (status: ModelsResponse["status"] = "ok", progress = ""): ModelsResponse => ({ active_tier: "medium", status, progress, tiers: [] });
const UI_DONE: InstallOutcome = { kind: "done", reply: { ok: true, target: "ui_obsidian", tag: "v0.1.1", version: "0.1.1" } };

function rig(options: { auto?: Partial<Record<Channel, boolean>>; attempts?: Attempts; models?: ModelsResponse[] } = {}) {
  const state = { updates: found() as UpdatesResponse | null, stored: options.attempts ?? {}, auto: { ui: true, models: false, ...options.auto } };
  const replies = options.models ?? [modelState()];
  const notices: string[] = [];
  const seen: string[] = [];
  const outcomes: Record<Channel, () => InstallOutcome | Promise<InstallOutcome>> = { ui: () => UI_DONE, models: () => ({ kind: "started", progress: "Starting" }) };
  const install = vi.fn(async (channel: Channel) => outcomes[channel]());
  const getUpdates = vi.fn(async (_force: boolean) => state.updates);
  const api = { getModels: async () => (replies.length > 1 ? replies.shift()! : replies[0]!), selectModel: vi.fn() };
  const switcher = new ModelSwitcher(api, () => controller.updates && seen.push(controller.view("models").status), () => {}, 0);
  const controller: UpdateController = new UpdateController(
    {
      version: "0.1.0",
      auto: () => state.auto,
      loadAttempts: () => state.stored,
      saveAttempts: (attempts) => void (state.stored = attempts),
      getUpdates,
      install,
      notify: (text) => void notices.push(text),
    },
    () => {},
    switcher,
  );
  const installed = () => install.mock.calls.map(([channel]) => channel);
  return { controller, switcher, state, outcomes, installed, getUpdates, notices, seen, api };
}

describe("channels", () => {
  it("installs a new UI by itself and leaves the model alone", async () => {
    const r = rig();
    r.state.updates = found("0.1.1", "models-v2");
    await r.controller.check();
    expect(r.installed()).toEqual(["ui"]);
    expect(r.api.selectModel).not.toHaveBeenCalled();
    expect(r.notices).toEqual(["FlowFix software updated to v0.1.1"]);
    expect(r.controller.view("models")).toMatchObject({ status: "Update available: models-v2", canInstall: true });
  });

  it("only offers a new model until the user asks for it", async () => {
    const r = rig({ models: [modelState("downloading", "Downloading 40%"), modelState()] });
    r.state.updates = found("0.1.0", "models-v2");
    await r.controller.check();
    expect(r.installed()).toEqual([]);
    expect(r.controller.view("models")).toMatchObject({ available: true, canInstall: true });
    expect(r.controller.view("ui")).toMatchObject({ status: "v0.1.0 (up to date)", canInstall: false });
    r.outcomes.models = () => {
      r.state.updates = found("0.1.0", "models-v2", "models-v2");
      return { kind: "started", progress: "Starting" };
    };
    expect(await r.controller.install("models")).toEqual({ text: "FlowFix model updated to models-v2", isError: false });
    expect(r.installed()).toEqual(["models"]);
    expect(r.seen).toEqual(expect.arrayContaining(["Starting", "Downloading 40%"]));
    expect(r.controller.view("models").status).toBe("models-v2 (up to date)");
  });

  it("installs a new model by itself once allowed, without the UI", async () => {
    const r = rig({ auto: { ui: true, models: true } });
    r.state.updates = found("0.1.0", "models-v2");
    r.outcomes.models = () => ((r.state.updates = found("0.1.0", "models-v2", "models-v2")), { kind: "started", progress: "" });
    await r.controller.check();
    expect(r.installed()).toEqual(["models"]);
    expect(r.notices).toEqual(["FlowFix model updated to models-v2"]);
  });

  it("goes on with the model if the UI could not be installed", async () => {
    const r = rig({ auto: { models: true } });
    r.state.updates = found("0.1.1", "models-v2");
    r.outcomes.ui = () => ({ kind: "failed", message: "no network" });
    r.outcomes.models = () => ((r.state.updates = found("0.1.1", "models-v2", "models-v2")), { kind: "started", progress: "" });
    await r.controller.check();
    expect(r.installed()).toEqual(["ui", "models"]);
    expect(r.notices).toEqual(["FlowFix model updated to models-v2"]);
    expect(r.controller.view("ui")).toMatchObject({ isError: true, canInstall: true, status: "Update available: v0.1.1. The last try failed: no network" });
  });

  it("installs nothing by itself with both toggles off", async () => {
    const r = rig({ auto: { ui: false } });
    r.state.updates = found("0.1.1", "models-v2");
    await r.controller.check();
    expect(r.installed()).toEqual([]);
    await r.controller.install("ui");
    expect(r.installed()).toEqual(["ui"]);
  });
});

describe("loop protection", () => {
  it("tries a release once, also when it installs but changes nothing", async () => {
    const r = rig();
    r.state.updates = found("0.1.1");
    await r.controller.check();
    await r.controller.check(true);
    expect(r.installed()).toEqual(["ui"]);
    expect(r.state.stored).toEqual({ ui: "v0.1.1" });
    r.state.updates = found("0.1.2");
    await r.controller.check();
    expect(r.installed()).toEqual(["ui", "ui"]);
  });

  it("remembers the attempt before installing, across restarts, but obeys a click", async () => {
    const r = rig({ attempts: { ui: "v0.1.1" } });
    r.state.updates = found("0.1.1");
    await r.controller.check();
    expect(r.installed()).toEqual([]);
    await r.controller.install("ui");
    expect(r.installed()).toEqual(["ui"]);

    const next = rig();
    next.state.updates = found("0.1.1");
    let storedAtInstall: Attempts = {};
    next.outcomes.ui = () => ((storedAtInstall = next.state.stored), UI_DONE);
    await next.controller.check();
    expect(storedAtInstall).toEqual({ ui: "v0.1.1" });
  });

  it("installs once when checks overlap", async () => {
    const r = rig();
    r.state.updates = found("0.1.1");
    await Promise.all([r.controller.check(), r.controller.check(true), r.controller.check()]);
    expect(r.installed()).toEqual(["ui"]);
    expect(r.getUpdates).toHaveBeenCalledTimes(1);
  });

  it("tries a failed install again after a restart, not at every check", async () => {
    const r = rig();
    r.state.updates = found("0.1.1");
    r.outcomes.ui = () => ({ kind: "failed", message: "no network" });
    await r.controller.check();
    await r.controller.check();
    expect(r.installed()).toEqual(["ui"]);
    expect(r.state.stored.ui).toBeUndefined();
  });

  it("tries again later if the daemon was busy with another model", async () => {
    const r = rig({ auto: { models: true } });
    r.state.updates = found("0.1.0", "models-v2");
    r.outcomes.models = () => ({ kind: "busy" });
    await r.controller.check();
    await r.controller.check();
    expect(r.installed()).toEqual(["models", "models"]);
  });
});

it("reports a model update that did not take", async () => {
  const r = rig();
  r.state.updates = found("0.1.0", "models-v2");
  await r.controller.check();
  expect(await r.controller.install("models")).toMatchObject({ isError: true, text: expect.stringContaining("still using the old version") });
  expect(r.controller.view("models")).toMatchObject({ isError: true, canInstall: true });
});

it("says so when GitHub or the daemon cannot be reached", async () => {
  const r = rig();
  expect(r.controller.view("ui").status).toBe("v0.1.0 (checking…)");
  r.state.updates = { ...found(), error: "Could not query GitHub" };
  await r.controller.check();
  expect(r.controller.view("models")).toMatchObject({ status: "models-v1 (could not check for updates)", canInstall: false });
  r.state.updates = null;
  await r.controller.check();
  expect(r.controller.view("models").status).toBe("Not available, start or update the daemon");
});

it("checks every 6 hours until stopped", async () => {
  vi.useFakeTimers();
  const r = rig();
  r.controller.start();
  await vi.advanceTimersByTimeAsync(2 * CHECK_INTERVAL_MS);
  expect(r.getUpdates.mock.calls).toEqual([[false], [false]]);
  r.controller.stop();
  await vi.advanceTimersByTimeAsync(CHECK_INTERVAL_MS);
  expect(r.getUpdates).toHaveBeenCalledTimes(2);
  vi.useRealTimers();
});

it("reads replies strictly", () => {
  expect(readUpdates(200, found())).toEqual(found());
  expect([readUpdates(200, { ok: true }), readUpdates(404, found()), readUpdates(200, null)]).toEqual([null, null, null]);
  const chrome = { ok: true, target: "ui_chrome", tag: "v1", version: "1" };
  expect(readInstall("ui_chrome", 200, chrome)).toEqual({ kind: "done", reply: chrome });
  expect(readInstall("ui_obsidian", 200, chrome).kind).toBe("failed");
  expect(readInstall("model", 202, { progress: "x" })).toEqual({ kind: "started", progress: "x" });
  expect(readInstall("model", 409, {})).toEqual({ kind: "busy" });
  expect(readInstall("ui_chrome", 500, { detail: "boom" })).toEqual({ kind: "failed", message: "boom" });
  expect(readInstall("model", 404, {})).toMatchObject({ message: expect.stringContaining("cannot install updates") });
});

it("says what the daemon does about its own updates", () => {
  const status = (daemon?: Partial<NonNullable<UpdatesResponse["daemon"]>>): string =>
    daemonStatus({ ...found(), daemon: daemon && { current_version: "0.1.6", latest_version: "0.1.6", update_available: false, ...daemon } }, "0.1.5");
  expect(daemonStatus(null, undefined)).toBe("Not running");
  expect(daemonStatus(null, "0.1.6")).toBe("v0.1.6");
  expect(status()).toBe("v0.1.5 (too old to update itself, replace it once by hand)");
  expect(status({})).toBe("v0.1.6 (up to date)");
  expect(status({ latest_version: "0.1.7", update_available: true })).toBe("v0.1.6 (v0.1.7 installs by itself soon)");
  expect(status({ update_available: true, note: "automatic updates are off" })).toBe("v0.1.6 (automatic updates are off)");
});

it("repairs stored update settings", () => {
  expect(normalizeSettings(null)).toMatchObject({ autoUpdateUI: true, autoUpdateModel: false, updateAttempts: {} });
  expect(normalizeSettings({ autoUpdateUI: 0, autoUpdateModel: "yes", updateAttempts: { ui: "v1", models: 3, x: 1 } })).toMatchObject({
    autoUpdateUI: true, autoUpdateModel: false, updateAttempts: { ui: "v1" },
  });
});

describe("in Obsidian", () => {
  const DIR = ".obsidian/plugins/flowfix";
  const NEW = { "main.js": "new code", "styles.css": "new styles", "manifest.json": JSON.stringify({ id: "flowfix", version: "0.1.1" }) };
  let updates: UpdatesResponse;
  let models: ModelsResponse;
  let files: Record<string, string>;
  let bundle: Record<string, string>;
  let disk: Record<string, string>;
  let failOn: string;
  let log: string[];
  let plugin: FlowFixPlugin & stub.Plugin;

  beforeEach(() => {
    stub.requests.length = stub.notices.length = 0;
    stub.setApiVersionOk(true);
    [updates, models, bundle, failOn, log] = [found(), modelState(), { ...NEW }, "", []];
    files = { [`${DIR}/main.js`]: "old code", [`${DIR}/styles.css`]: "old styles", [`${DIR}/manifest.json`]: "old manifest" };
    disk = { ...files };
    stub.setResponder((url, body) => {
      if (url.endsWith("/health")) return { status: 200, json: { status: "ok", model: "m", device: "cpu", vram_mb: null, ready: true, version: "1", instance_id: "a" } };
      if (url.includes("/updates?")) return { status: 200, json: updates };
      if (url.endsWith("/models")) return { status: 200, json: models };
      if (!url.endsWith("/updates/install")) return { status: 200, json: { ok: true } };
      if (JSON.parse(body!).target === "ui_obsidian") return { status: 200, json: { ok: true, target: "ui_obsidian", tag: "v0.1.1", version: "0.1.1", files: bundle } };
      updates = found("0.1.0", "models-v2", "models-v2");
      return { status: 202, json: { ok: true, active_tier: "medium", status: "downloading", progress: "Downloading" } };
    });
  });
  afterEach(() => plugin.onunload());

  async function load(stored: object | null = null, manager: object | null = {}) {
    const step = (name: string) => async () => void log.push(name);
    const app = {
      vault: {
        getName: () => "V", getMarkdownFiles: () => [], on: () => ({}), configDir: ".obsidian",
        adapter: {
          read: async (path: string) => {
            if (!(path in disk)) throw new Error("ENOENT");
            return disk[path];
          },
          write: async (path: string, text: string) => {
            if (path.endsWith(failOn || "\0") && text === NEW[failOn as keyof typeof NEW]) throw new Error("EACCES");
            log.push(`write ${path}`);
            disk[path] = text;
          },
        },
      },
      metadataCache: { getFileCache: () => null, on: () => ({}) },
      workspace: { onLayoutReady: () => {} },
      ...(manager && { plugins: { loadManifests: step("loadManifests"), disablePlugin: step("disable"), enablePlugin: step("enable"), ...manager } }),
    };
    plugin = new (FlowFixPlugin as any)(app, stored);
    await plugin.onload();
    await plugin.client.reconnect();
  }
  const posts = () => stub.requests.filter((r) => r.method === "POST" && /install|select/.test(r.url)).map((r) => JSON.parse(r.body!));
  function row(name: string) {
    const setting = new stub.Setting();
    const group = plugin.tabs[0].getSettingDefinitions().find((d: any) => d.heading === "Updates");
    group.items.find((d: any) => d.name === name).render(setting);
    return setting;
  }

  it("replaces its three files on connect, reloads and says so, without touching the model", async () => {
    updates = found("0.1.1", "models-v2");
    await load();
    await vi.waitFor(() => expect(stub.notices).toEqual(["FlowFix software updated to v0.1.1"]));
    expect(stub.requests.find((r) => r.url.includes("/updates?"))!.url).toMatch(/\/updates\?client_version=0\.1\.0&force=false$/);
    expect(posts()).toEqual([{ target: "ui_obsidian" }]);
    expect(disk).toEqual({ [`${DIR}/main.js`]: NEW["main.js"], [`${DIR}/styles.css`]: NEW["styles.css"], [`${DIR}/manifest.json`]: NEW["manifest.json"] });
    expect(log).toEqual([`write ${DIR}/main.js`, `write ${DIR}/styles.css`, `write ${DIR}/manifest.json`, "loadManifests", "disable", "enable"]);
    expect((plugin.stored as any).updateAttempts).toEqual({ ui: "v0.1.1" });
  });

  it("does not install a release again after a restart", async () => {
    updates = found("0.1.1");
    await load({ updateAttempts: { ui: "v0.1.1" } });
    await vi.waitFor(() => expect(plugin.updates.view("ui").status).toBe("Update available: v0.1.1"));
    expect(posts()).toEqual([]);
    expect(disk).toEqual(files);
  });

  it.each<[string, () => void, string]>([
    ["lacks a file", () => delete bundle["styles.css"], "no usable styles.css"],
    ["has an empty file", () => void (bundle["main.js"] = " "), "no usable main.js"],
    ["belongs to another plugin", () => void (bundle["manifest.json"] = '{"id":"other"}'), "not for this plugin"],
    ["has a broken manifest", () => void (bundle["manifest.json"] = "<html>"), "not for this plugin"],
    ["needs a newer Obsidian", () => {
      bundle["manifest.json"] = '{"id":"flowfix","minAppVersion":"9.0.0"}';
      stub.setApiVersionOk(false);
    }, "needs Obsidian 9.0.0"],
    ["cannot be written completely", () => void (failOn = "manifest.json"), "EACCES"],
  ])("keeps the old files if the release %s", async (_name, arrange, message) => {
    updates = found("0.1.1");
    arrange();
    await load();
    await vi.waitFor(() => expect(plugin.updates.view("ui").status).toContain(message));
    expect(disk).toEqual(files);
    expect(log).not.toContain("disable");
    expect(stub.notices).toEqual([]);
  });

  it.each<[string, object | null]>([
    ["is missing", null],
    ["fails", { enablePlugin: async () => { throw new Error("no"); } }],
  ])("asks for a restart if Obsidian's plugin manager %s", async (_name, manager) => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    updates = found("0.1.1");
    await load(null, manager);
    await vi.waitFor(() => expect(stub.notices).toEqual(["FlowFix software updated to v0.1.1. Restart to finish."]));
    expect(disk[`${DIR}/main.js`]).toBe("new code");
  });

  it("shows a new model and updates it on click, writing no files", async () => {
    updates = found("0.1.0", "models-v2");
    await load();
    const [ui, model] = [row("Software"), row("Model")];
    await vi.waitFor(() => expect(model.descEl.textContent).toBe("Update available: models-v2"));
    expect([ui.descEl.textContent, ui.buttonEl.disabled]).toEqual(["v0.1.0 (up to date)", true]);
    expect(row("Daemon").descEl.textContent).toMatch(/^v1 \(too old to update itself/);
    expect([model.buttonEl.textContent, model.buttonEl.disabled]).toEqual(["Update model", false]);
    expect(posts()).toEqual([]);

    models = modelState("downloading", "Downloading 40%");
    model.buttonEl.click();
    expect([model.buttonEl.textContent, model.buttonEl.disabled]).toEqual(["Updating…", true]);
    await vi.waitFor(() => expect(model.descEl.textContent).toBe("Downloading 40%"), 3000);
    models = modelState();
    await vi.waitFor(() => expect(stub.notices).toEqual(["FlowFix model updated to models-v2"]), 3000);
    await vi.waitFor(() => expect(model.descEl.textContent).toBe("models-v2 (up to date)"));
    expect(posts()).toEqual([{ target: "model" }]);
    expect(log).toEqual([]);
    expect(plugin.status.textContent).toBe("FlowFix");
  });

  it("updates the model by itself as soon as that is turned on", async () => {
    updates = found("0.1.0", "models-v2");
    await load();
    await vi.waitFor(() => expect(plugin.updates.view("models").available).toBe(true));
    expect(posts()).toEqual([]);
    await plugin.tabs[0].setControlValue("autoUpdateModel", true);
    await vi.waitFor(() => expect(stub.notices).toEqual(["FlowFix model updated to models-v2"]), 3000);
    expect(posts()).toEqual([{ target: "model" }]);
    expect(log).toEqual([]);
  });

  it("checks past the cache on request", async () => {
    await load({ autoUpdateUI: false });
    const check = row("Check for updates");
    await vi.waitFor(() => expect(check.descEl.textContent).toContain("Last checked"));
    updates = found("0.1.1");
    check.buttonEl.click();
    expect([check.buttonEl.textContent, check.buttonEl.disabled]).toEqual(["Checking…", true]);
    await vi.waitFor(() => expect(row("Software").descEl.textContent).toBe("Update available: v0.1.1"));
    expect(stub.requests.some((r) => r.url.endsWith("force=true"))).toBe(true);
    expect(posts()).toEqual([]);
  });
});
