import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import manifest from "../static/manifest.json";
import { DAEMON_URL } from "../src/client";
import { DEFAULT_SETTINGS, isSiteOn, normalizeSettings, siteToggle } from "../src/config";
import type { CorrectionReply, Forgotten, Status } from "../src/messages";
import { startBackground } from "../src/router";

const ID = "edoihophemphcpaplfnflimocdnfmjom";
const PAGE = { id: ID, url: "https://example.com/", tab: { id: 1 } };
const POPUP = { id: ID, url: `chrome-extension://${ID}/popup.html` };
const HEALTH = { status: "ok", model: "m", device: "cuda:0", vram_mb: 1, ready: true, version: "1", instance_id: "a" };

function area() {
  const data: Record<string, unknown> = {};
  return { data, get: async (key: string) => ({ [key]: structuredClone(data[key]) }), set: async (values: object) => void Object.assign(data, structuredClone(values)) };
}

const MINUTES_6H = 360;
/** `local` and `version` are what a restarted worker would find. `disk.version` is in the folder Chrome loaded. */
function rig({ local = area(), version = "0.1.0", alarm = undefined as object | undefined, tabs = [] as object[] } = {}) {
  const disk = { version };
  const executeScript = vi.fn(async (_: unknown) => []);
  const session = area();
  const on: Record<string, (event?: any) => void> = {};
  const event = (name: string) => ({ addListener: (l: (event?: any) => void) => void (on[name] = l) });
  const reload = vi.fn();
  const createAlarm = vi.fn(async () => {});
  const calls: { method: string; path: string; body: any; init: RequestInit }[] = [];
  const answers: Record<string, () => Response | Promise<Response>> = {};
  const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });
  answers["/health"] = () => json(HEALTH);
  answers["/correct"] = () => json({ doc_version: 1, action: "keep" });
  let listener: (message: unknown, sender: unknown, respond: (value: unknown) => void) => boolean;
  const api = {
    runtime: {
      id: ID,
      getURL: (path: string) => `chrome-extension://${ID}/${path}`,
      onMessage: { addListener: (l: typeof listener) => (listener = l) },
      getManifest: () => ({ version }),
      onStartup: event("startup"),
      onInstalled: event("installed"),
      reload,
    },
    alarms: { get: async () => alarm, create: createAlarm, onAlarm: event("alarm") },
    storage: { local, session },
    tabs: { query: async () => tabs },
    scripting: { executeScript },
  } as unknown as typeof chrome;
  const fetcher = (async (url: string, init: RequestInit) => {
    if (url === `chrome-extension://${ID}/manifest.json`) return json(disk);
    const path = url.slice(DAEMON_URL.length);
    calls.push({ method: init.method!, path, body: init.body ? JSON.parse(init.body as string) : null, init });
    return (answers[path] ?? answers[path.split("?")[0]!] ?? (() => json({ ok: true })))();
  }) as typeof fetch;
  startBackground(api, fetcher);
  const send = <T>(message: unknown, sender: unknown = PAGE): Promise<T> =>
    new Promise((resolve, reject) => {
      if (!listener(message, sender, resolve as (value: unknown) => void)) reject(new Error("not handled"));
    });
  const paths = (path: string) => calls.filter((c) => c.path === path || c.path.startsWith(`${path}?`));
  return { local, session, calls, answers, json, send, paths, on, reload, createAlarm, disk, executeScript };
}

beforeEach(() => void vi.useFakeTimers({ toFake: ["Date", "setTimeout", "clearTimeout"] }));
afterEach(() => void vi.useRealTimers());

describe("manifest", () => {
  it("asks for little and only reaches the local daemon", () => {
    expect(manifest.manifest_version).toBe(3);
    expect(manifest.permissions).toEqual(["storage", "activeTab", "alarms", "scripting"]);
    // Needed to put the script back into open tabs after an update. The policy still limits requests to the daemon.
    expect(manifest.host_permissions).toEqual(["<all_urls>"]);
    expect(manifest.content_security_policy.extension_pages).toContain(`connect-src 'self' ${DAEMON_URL};`);
    expect(manifest).not.toHaveProperty("externally_connectable");
    expect(manifest).not.toHaveProperty("web_accessible_resources");
  });
});

describe("requests", () => {
  it("forwards a correction as JSON without credentials and returns the reply", async () => {
    const { send, paths } = rig();
    const request = { doc_version: 1, target_word: "teh" };
    const answer = await send<CorrectionReply>({ type: "correct", request });
    expect(answer).toEqual({ reply: { doc_version: 1, action: "keep" }, retryInMs: 0 });
    const [call] = paths("/correct");
    expect(call).toMatchObject({ method: "POST", body: request, init: { credentials: "omit", headers: { "Content-Type": "application/json" } } });
  });

  it("routes a batch to its own endpoint", async () => {
    const { send, paths } = rig();
    await send({ type: "correct-batch", request: { doc_version: 1, words: [] } });
    expect(paths("/correct-batch")).toHaveLength(1);
  });

  it("refuses messages from other extensions", async () => {
    const { send, calls } = rig();
    await expect(send({ type: "correct", request: {} }, { id: "other" })).rejects.toThrow("not handled");
    expect(calls).toEqual([]);
  });

  it("does not let a page change settings", async () => {
    const { send, local } = rig();
    await send({ type: "update-settings", patch: { enabled: false } }, PAGE);
    expect(local.data).toEqual({});
    await send({ type: "update-settings", patch: { enabled: false } }, POPUP);
    expect(local.data.settings).toMatchObject({ enabled: false });
  });

  it("allows three requests at a time", async () => {
    const { send, answers, json, paths } = rig();
    let release = (): void => {};
    const gate = new Promise<void>((resolve) => (release = resolve));
    answers["/correct"] = () => gate.then(() => json({ action: "keep" }));
    const all = [1, 2, 3, 4].map(() => send<CorrectionReply>({ type: "correct", request: {} }));
    expect((await all[3]!).reply).toBeNull();
    release();
    await Promise.all(all);
    expect(paths("/correct")).toHaveLength(3);
  });
});

describe("an unavailable daemon", () => {
  it("backs off while offline, then tries again", async () => {
    const { send, answers, json, paths } = rig();
    answers["/correct"] = () => Promise.reject(new TypeError("Failed to fetch"));
    const correct = () => send<CorrectionReply>({ type: "correct", request: {} });
    expect(await correct()).toEqual({ reply: null, retryInMs: 2000 });
    await correct();
    expect(paths("/correct")).toHaveLength(1);
    vi.advanceTimersByTime(2001);
    expect((await correct()).retryInMs).toBe(4000);
    vi.advanceTimersByTime(4001);
    answers["/correct"] = () => json({ action: "keep" });
    expect((await correct()).reply).toEqual({ action: "keep" });
  });

  it("reports a refused origin even though health looks fine", async () => {
    const { send, answers, json } = rig();
    answers["/vault-vocab"] = () => json({ detail: "forbidden" }, 403);
    expect((await send<Status>({ type: "status", recheck: true }, POPUP)).state).toBe("blocked");
    answers["/vault-vocab"] = () => json({ ok: true });
    expect((await send<Status>({ type: "status", recheck: true }, POPUP)).state).toBe("online");
  });

  it("reports a model that is still loading", async () => {
    const { send, answers, json } = rig();
    answers["/health"] = () => json({ ...HEALTH, ready: false });
    expect(await send<Status>({ type: "status" }, POPUP)).toMatchObject({ state: "loading", health: { model: "m" } });
  });

  it("queues feedback and delivers it in order later", async () => {
    const { send, answers, paths, session } = rig();
    answers["/feedback"] = () => Promise.reject(new TypeError("Failed to fetch"));
    await send({ type: "feedback", item: { typed: "a" } });
    await send({ type: "feedback", item: { typed: "b" } });
    expect(session.data.feedback).toHaveLength(2);
    delete answers["/feedback"];
    await send({ type: "status", recheck: true }, POPUP);
    expect(paths("/feedback").map((c) => c.body.typed)).toEqual(["a", "a", "b"]);
    expect(session.data.feedback).toEqual([]);
  });
});

describe("models", () => {
  const MODELS = { active_tier: "medium", status: "ok", progress: "", tiers: [] };
  const select = { type: "select-model", tier: "large", deleteOthers: true };

  it("reads and selects through the worker", async () => {
    const { send, answers, json, paths } = rig();
    answers["/models"] = () => json(MODELS);
    expect(await send({ type: "models" }, POPUP)).toEqual(MODELS);
    const done = { ok: true, active_tier: "large", status: "ok", deleted_tiers: ["medium"], freed_mb: 64.8 };
    answers["/models/select"] = () => json(done);
    expect(await send(select, POPUP)).toEqual({ kind: "done", reply: done });
    expect(paths("/models/select")[0]).toMatchObject({ method: "POST", body: { tier: "large", delete_others: true }, init: { credentials: "omit" } });
  });

  it("tells a started, a busy and an unreachable daemon apart", async () => {
    const { send, answers, json } = rig();
    answers["/models/select"] = () => json({ ok: true, active_tier: "medium", status: "downloading", progress: "10%" }, 202);
    expect(await send(select, POPUP)).toEqual({ kind: "started", progress: "10%" });
    answers["/models/select"] = () => json({ detail: "model switch already in progress" }, 409);
    expect(await send(select, POPUP)).toEqual({ kind: "busy" });
    answers["/models/select"] = () => Promise.reject(new DOMException("slow", "TimeoutError"));
    expect(await send(select, POPUP)).toEqual({ kind: "started", progress: "" });
    answers["/models"] = answers["/models/select"] = () => Promise.reject(new TypeError("Failed to fetch"));
    expect(await send(select, POPUP)).toMatchObject({ kind: "failed" });
    expect(await send({ type: "models" }, POPUP)).toBeNull();
  });

  it("does not let a page read or switch models", async () => {
    const { send, calls } = rig();
    expect(await send({ type: "models" }, PAGE)).toBeNull();
    expect(await send(select, PAGE)).toBeNull();
    expect(calls).toEqual([]);
  });
});

describe("updates", () => {
  const info = (channel: "ui" | "models", current: string, latest: string) => ({
    channel, current_version: current, latest_version: latest, latest_tag: channel === "ui" ? `v${latest}` : latest,
    update_available: current !== latest, published_at: null, release_notes: "",
  });
  const available = (ui = "0.1.0", models = "models-v1") => ({
    checked_at: "2026-12-28T17:25:00Z",
    ui: info("ui", "0.1.0", ui),
    models: { ...info("models", "models-v1", models), active_tier: "medium" },
  });
  const INSTALLED = { ok: true, target: "ui_chrome", tag: "v0.1.1", version: "0.1.1", reload_required: true, dist_dir: "/daemon/dist" };
  const CHECK = { type: "get-updates", force: true };
  const targets = (r: ReturnType<typeof rig>) => r.paths("/updates/install").map((c) => c.body);
  function updateRig(found: object, options: Parameters<typeof rig>[0] = {}) {
    const r = rig(options);
    r.answers["/updates"] = () => r.json(found);
    r.answers["/updates/install"] = () => {
      if (targets(r).at(-1).target !== "ui_chrome") return r.json({ ok: true, active_tier: "medium", status: "downloading", progress: "Downloading" }, 202);
      r.disk.version = "0.1.1";
      return r.json(INSTALLED);
    };
    return r;
  }
  const settle = () => vi.advanceTimersByTimeAsync(0);

  it("asks with its own version and returns what the daemon found", async () => {
    const r = updateRig(available());
    expect(await r.send(CHECK, POPUP)).toEqual(available());
    expect(r.paths("/updates")[0]!.path).toBe("/updates?client_version=0.1.0&force=true");
    expect(targets(r)).toEqual([]);
    expect(r.reload).not.toHaveBeenCalled();
  });

  it("installs a new UI by itself and reloads, without touching the model", async () => {
    const r = updateRig(available("0.1.1", "models-v2"));
    await r.send(CHECK, POPUP);
    expect(targets(r)).toEqual([{ target: "ui_chrome" }]);
    expect(r.reload).toHaveBeenCalledTimes(1);
    expect(r.paths("/models/select")).toEqual([]);
    expect(r.local.data.updateAttempts).toEqual({ ui: "v0.1.1" });
  });

  it("does not try the same release again after a reload that changed nothing", async () => {
    const first = updateRig(available("0.1.1"));
    await first.send(CHECK, POPUP);
    const second = updateRig(available("0.1.1"), { local: first.local });
    second.on.installed!({ reason: "update" });
    await settle();
    await second.send(CHECK, POPUP);
    expect(second.paths("/updates").length).toBeGreaterThan(0);
    expect(targets(second)).toEqual([]);
    expect(second.reload).not.toHaveBeenCalled();
    const third = updateRig(available("0.1.2"), { local: first.local });
    await third.send(CHECK, POPUP);
    expect(targets(third)).toEqual([{ target: "ui_chrome" }]);
  });

  it("says so instead of reloading when the daemon updated another folder, and tries again after a restart", async () => {
    const r = updateRig(available("0.1.1"));
    r.answers["/updates/install"] = () => r.json(INSTALLED);
    const shown = await r.send<any>(CHECK, POPUP);
    expect(r.reload).not.toHaveBeenCalled();
    expect(shown.ui.install_error).toContain("another folder than the one that was updated (/daemon/dist)");
    await r.send(CHECK, POPUP);
    expect(targets(r)).toHaveLength(1);

    const next = updateRig(available("0.1.1"), { local: r.local });
    await next.send(CHECK, POPUP);
    expect(targets(next)).toHaveLength(1);
    expect(next.reload).toHaveBeenCalledTimes(1);
  });

  it("starts using files that were replaced without it, once per version", async () => {
    const r = updateRig(available("0.1.1"));
    r.disk.version = "0.1.1";
    r.on.startup!();
    await settle();
    expect(r.reload).toHaveBeenCalledTimes(1);
    expect(targets(r)).toEqual([]);

    const stuck = updateRig(available(), { local: r.local });
    stuck.disk.version = "0.1.1";
    await stuck.send(CHECK, POPUP);
    expect(stuck.reload).not.toHaveBeenCalled();
  });

  it("believes the files when the daemon answers with an error after replacing them", async () => {
    const r = updateRig(available("0.1.1"));
    r.answers["/updates/install"] = () => ((r.disk.version = "0.1.1"), r.json({ detail: "late" }, 500));
    await r.send(CHECK, POPUP);
    expect(r.reload).toHaveBeenCalledTimes(1);
  });

  it("revives open tabs after an update", async () => {
    const r = rig({ tabs: [{ id: 1 }, { id: 2, discarded: true }, { id: 3 }] });
    r.executeScript.mockRejectedValueOnce(new Error("Cannot access a chrome:// URL"));
    r.on.installed!({ reason: "update" });
    await settle();
    expect(r.executeScript.mock.calls.map(([call]) => call)).toEqual([1, 3].map((tabId) => ({ target: { tabId, allFrames: true }, files: ["content.js"] })));
    r.on.installed!({ reason: "chrome_update" });
    await settle();
    expect(r.executeScript).toHaveBeenCalledTimes(2);
  });

  it("does not reload when the install failed", async () => {
    const r = updateRig(available("0.1.1"));
    r.answers["/updates/install"] = () => r.json({ ok: false, detail: "RuntimeError: no zip" }, 500);
    await r.send(CHECK, POPUP);
    await r.send(CHECK, POPUP);
    expect(targets(r)).toHaveLength(1);
    expect(r.reload).not.toHaveBeenCalled();
    expect(await r.send({ type: "install-update", channel: "ui" }, POPUP)).toEqual({ kind: "failed", message: "RuntimeError: no zip" });
  });

  it("waits for a click before updating the model, unless allowed", async () => {
    const r = updateRig(available("0.1.0", "models-v2"));
    await r.send(CHECK, POPUP);
    expect(targets(r)).toEqual([]);
    expect(await r.send({ type: "install-update", channel: "models" }, POPUP)).toEqual({ kind: "started", progress: "Downloading" });
    expect(targets(r)).toEqual([{ target: "model" }]);

    const auto = updateRig(available("0.1.0", "models-v2"));
    await auto.send({ type: "update-settings", patch: { autoUpdateModel: true } }, POPUP);
    await auto.send(CHECK, POPUP);
    await auto.send(CHECK, POPUP);
    expect(targets(auto)).toEqual([{ target: "model" }]);
    expect([r.reload, auto.reload].map((f) => f.mock.calls.length)).toEqual([0, 0]);
  });

  it("leaves the UI alone when its toggle is off", async () => {
    const r = updateRig(available("0.1.1"));
    await r.send({ type: "update-settings", patch: { autoUpdateUI: false } }, POPUP);
    await r.send(CHECK, POPUP);
    expect(targets(r)).toEqual([]);
    await r.send({ type: "install-update", channel: "ui" }, POPUP);
    expect(targets(r)).toEqual([{ target: "ui_chrome" }]);
    expect(r.reload).toHaveBeenCalledTimes(1);
  });

  it("never lets a page or another extension check or install", async () => {
    const r = updateRig(available("0.1.1", "models-v2"));
    expect(await r.send(CHECK, PAGE)).toBeNull();
    expect(await r.send({ type: "install-update", channel: "ui" }, PAGE)).toBeNull();
    expect(await r.send({ type: "install-update", channel: "models" }, PAGE)).toBeNull();
    await expect(r.send(CHECK, { id: "other" })).rejects.toThrow("not handled");
    expect(r.calls).toEqual([]);
    expect(r.reload).not.toHaveBeenCalled();
  });

  it("checks on startup, for a new daemon and every 6 hours, but not each time the worker wakes", async () => {
    const r = updateRig(available());
    await settle();
    expect(r.createAlarm).toHaveBeenCalledWith("check-updates", { periodInMinutes: MINUTES_6H });
    r.on.startup!();
    await settle();
    expect(r.paths("/updates").map((c) => c.path)).toEqual(["/updates?client_version=0.1.0&force=true"]);
    await r.send({ type: "status", recheck: true }, POPUP);
    await settle();
    expect(r.paths("/updates")).toHaveLength(1);
    r.answers["/health"] = () => r.json({ ...HEALTH, instance_id: "b" });
    await r.send({ type: "status", recheck: true }, POPUP);
    await settle();
    expect(r.paths("/updates")).toHaveLength(2);
    r.on.alarm!({ name: "check-updates" });
    await settle();
    expect(r.paths("/updates")).toHaveLength(3);
  });

  it("does not restart the period of an alarm that is already set", async () => {
    const r = updateRig(available(), { alarm: { name: "check-updates" } });
    await settle();
    expect(r.createAlarm).not.toHaveBeenCalled();
  });
});

describe("vocabulary", () => {
  it("sends ignored words once per daemon start", async () => {
    const { send, answers, json, paths } = rig();
    await send({ type: "update-settings", patch: { ignoreList: "Annicch, x\nflowfix" } }, POPUP);
    await send({ type: "status", recheck: true }, POPUP);
    await send({ type: "status", recheck: true }, POPUP);
    expect(paths("/vault-vocab").map((c) => c.body.custom)).toEqual([["Annicch", "flowfix"]]);
    answers["/health"] = () => json({ ...HEALTH, instance_id: "b" });
    await send({ type: "status", recheck: true }, POPUP);
    expect(paths("/vault-vocab")).toHaveLength(2);
  });
});

describe("stored state", () => {
  it("counts fixes and keeps rejected words when several tabs report at once", async () => {
    const { send, local } = rig();
    await send({ type: "fixed", count: 3 });
    await Promise.all(["teh", "wrod"].map((word) => send({ type: "rejected", word })));
    expect(local.data.settings).toMatchObject({ rejectedWords: ["teh", "wrod"] });
    expect((await send<Status>({ type: "status" }, POPUP)).fixCount).toBe(1);
  });

  it("repairs damaged settings", () => {
    expect(normalizeSettings({ enabled: "yes", realWordThreshold: 7, delayedWords: 1.6, pausedSites: "x", junk: 1 })).toEqual({
      ...DEFAULT_SETTINGS,
      realWordThreshold: 1,
      delayedWords: 2,
    });
  });
});

describe("forgetting", () => {
  const forget = (r: ReturnType<typeof rig>, what: unknown) => r.send<Forgotten>({ type: "forget", what }, POPUP);

  it("takes a word off the list and out of the daemon", async () => {
    const r = rig();
    r.answers["/health"] = () => r.json({ ...HEALTH, can_forget: true });
    for (const word of ["hsrd", "itts"]) await r.send({ type: "rejected", word });
    expect(await forget(r, ["hsrd"])).toMatchObject({ settings: { rejectedWords: ["itts"] }, outcome: "done" });
    expect(r.paths("/feedback").map((c) => c.body)).toEqual([{ forget: ["hsrd"] }]);
    expect(r.local.data.forgottenAt).toBeUndefined();
    expect(await forget(r, "all")).toMatchObject({ settings: { rejectedWords: [] }, outcome: "done" });
    expect(r.paths("/feedback").at(-1)!.body).toEqual({ forget: "all" });
    expect(r.local.data.forgottenAt).toBeTypeOf("number");
  });

  it("says so when the daemon is too old or not running", async () => {
    const r = rig();
    expect((await forget(r, "all")).outcome).toBe("unsupported");
    expect(r.paths("/feedback")).toHaveLength(0);
    const off = rig();
    off.answers["/health"] = () => Promise.reject(new TypeError("Failed to fetch"));
    expect((await forget(off, "all")).outcome).toBe("later");
    expect(off.session.data.feedback).toEqual([{ forget: "all" }]);
  });

  it("is not available to pages", async () => {
    const r = rig();
    r.answers["/health"] = () => r.json({ ...HEALTH, can_forget: true });
    await r.send({ type: "forget", what: "all" });
    await r.send({ type: "feedback", item: { forget: "all" } });
    expect(r.paths("/feedback")).toHaveLength(0);
  });
});

describe("sites", () => {
  it("pauses one site", () => {
    const paused = { ...DEFAULT_SETTINGS, ...siteToggle(DEFAULT_SETTINGS, "a.com", false) };
    expect([isSiteOn(paused, "a.com"), isSiteOn(paused, "b.com")]).toEqual([false, true]);
    expect(isSiteOn({ ...paused, ...siteToggle(paused, "a.com", true) }, "a.com")).toBe(true);
  });

  it("runs only on chosen sites", () => {
    const chosen = { ...DEFAULT_SETTINGS, siteMode: "chosen" as const };
    expect(isSiteOn(chosen, "a.com")).toBe(false);
    const on = { ...chosen, ...siteToggle(chosen, "a.com", true) };
    expect([isSiteOn(on, "a.com"), isSiteOn(on, "b.com")]).toEqual([true, false]);
  });
});
