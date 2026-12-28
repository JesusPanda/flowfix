import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import manifest from "../static/manifest.json";
import { DAEMON_URL } from "../src/client";
import { DEFAULT_SETTINGS, isSiteOn, normalizeSettings, siteToggle } from "../src/config";
import type { CorrectionReply, Status } from "../src/messages";
import { startBackground } from "../src/router";

const ID = "edoihophemphcpaplfnflimocdnfmjom";
const PAGE = { id: ID, url: "https://example.com/", tab: { id: 1 } };
const POPUP = { id: ID, url: `chrome-extension://${ID}/popup.html` };
const HEALTH = { status: "ok", model: "m", device: "cuda:0", vram_mb: 1, ready: true, version: "1", instance_id: "a" };

function area() {
  const data: Record<string, unknown> = {};
  return { data, get: async (key: string) => ({ [key]: structuredClone(data[key]) }), set: async (values: object) => void Object.assign(data, structuredClone(values)) };
}

function rig() {
  const local = area();
  const session = area();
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
    },
    storage: { local, session },
  } as unknown as typeof chrome;
  const fetcher = (async (url: string, init: RequestInit) => {
    const path = url.slice(DAEMON_URL.length);
    calls.push({ method: init.method!, path, body: init.body ? JSON.parse(init.body as string) : null, init });
    return (answers[path] ?? (() => json({ ok: true })))();
  }) as typeof fetch;
  startBackground(api, fetcher);
  const send = <T>(message: unknown, sender: unknown = PAGE): Promise<T> =>
    new Promise((resolve, reject) => {
      if (!listener(message, sender, resolve as (value: unknown) => void)) reject(new Error("not handled"));
    });
  const paths = (path: string) => calls.filter((c) => c.path === path);
  return { local, session, calls, answers, json, send, paths };
}

beforeEach(() => void vi.useFakeTimers({ toFake: ["Date", "setTimeout", "clearTimeout"] }));
afterEach(() => void vi.useRealTimers());

describe("manifest", () => {
  it("asks for little and only reaches the local daemon", () => {
    expect(manifest.manifest_version).toBe(3);
    expect(manifest.permissions).toEqual(["storage", "activeTab"]);
    expect(manifest.host_permissions).toEqual([`${DAEMON_URL}/*`]);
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
