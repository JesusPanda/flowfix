import { readFileSync } from "node:fs";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { normalizeSettings } from "../src/config";
import type { DaemonState, PopupMessage } from "../src/messages";
import type { ForgetOutcome, InstallOutcome, ModelsResponse, ModelTier, SelectOutcome, UpdatesResponse } from "../src/shared";

const html = readFileSync("static/popup.html", "utf8");
const $ = <T extends HTMLElement>(id: string): T => document.getElementById(id) as T;
const row = () => ({
  tier: $<HTMLSelectElement>("modelTier").value,
  canPick: !$<HTMLSelectElement>("modelTier").disabled,
  canSwitch: !$<HTMLButtonElement>("switchModel").disabled,
  note: $("modelNote").textContent,
});
function models(active: ModelTier, status: ModelsResponse["status"] = "ok", over: Partial<ModelsResponse> = {}): ModelsResponse {
  const tiers = (["small", "medium", "large"] as const).map((id) => ({
    id, label: id, params_m: 1, disk_mb: 250, vram_mb: 1, installed: id === active, active: id === active, description: `About ${id}`,
  }));
  return { active_tier: active, status, progress: "", tiers, ...over };
}

let sent: PopupMessage[];
let state: DaemonState;
let current: ModelsResponse | null;
let select: () => SelectOutcome;
let found: UpdatesResponse | null;
let install: () => InstallOutcome | null;
let stored: object;
let forgotten: ForgetOutcome = "done";
function updates(ui: string, model: string, runs = "models-v1"): UpdatesResponse {
  const rest = { published_at: null, release_notes: "" };
  return {
    checked_at: "2026-12-28T17:25:00Z",
    ui: { channel: "ui", current_version: "0.1.0", latest_version: ui, latest_tag: `v${ui}`, update_available: ui !== "0.1.0", ...rest },
    models: { channel: "models", active_tier: "medium", current_version: runs, latest_version: model, latest_tag: model, update_available: model !== runs, ...rest },
  };
}
const updateRow = (id: "UI" | "Model") => ({
  status: $(`update${id}Status`).textContent,
  shown: !$(`update${id}`).hidden,
  enabled: !$<HTMLButtonElement>(`update${id}`).disabled,
});
const tick = (ms = 0) => vi.advanceTimersByTimeAsync(ms);
const count = (type: PopupMessage["type"]) => sent.filter((m) => m.type === type).length;

async function open(): Promise<void> {
  vi.resetModules();
  document.body.innerHTML = new DOMParser().parseFromString(html, "text/html").body.innerHTML;
  await import("../src/popup");
  await tick();
}
function pick(tier: ModelTier): void {
  $<HTMLSelectElement>("modelTier").value = tier;
  $("modelTier").dispatchEvent(new Event("change"));
}

beforeEach(() => {
  vi.useFakeTimers();
  [sent, state, current, found, stored] = [[], "online", models("medium"), updates("0.1.0", "models-v1"), {}];
  vi.stubGlobal("chrome", {
    runtime: {
      getManifest: () => ({ version: "0.1.0" }),
      sendMessage: async (message: PopupMessage) => {
        sent.push(message);
        if (message.type === "models") return current;
        if (message.type === "select-model") return select();
        if (message.type === "get-updates") return found;
        if (message.type === "install-update") return install();
        if (message.type === "forget") {
          const rejectedWords = message.what === "all" ? [] : normalizeSettings(stored).rejectedWords.filter((w) => !message.what.includes(w));
          return { settings: (stored = normalizeSettings({ ...stored, rejectedWords })), outcome: forgotten };
        }
        if (message.type === "update-settings") return (stored = normalizeSettings({ ...stored, ...message.patch }));
        return { state, health: { model: current?.active_tier ?? "", device: "cpu" }, latencyMs: null, fixCount: 0 };
      },
    },
    storage: { local: { get: async () => ({ settings: stored }) } },
    tabs: { query: async () => [] },
  });
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

it("shows the three sizes and asks for a press before switching", async () => {
  await open();
  expect([...$<HTMLSelectElement>("modelTier").options].map((o) => o.text)).toEqual(["Small 17M", "Medium 32M", "Large 125M"]);
  expect(row()).toEqual({ tier: "medium", canPick: true, canSwitch: false, note: "Installed & active" });
  pick("large");
  expect(row()).toMatchObject({ canSwitch: true, note: "Downloads about 250 MB. Switching deletes unused models automatically." });
  expect(count("select-model")).toBe(0);
});

it("switches at once when the model is installed", async () => {
  await open();
  pick("large");
  select = () => {
    current = models("large");
    return { kind: "done", reply: { ok: true, active_tier: "large", status: "ok", freed_mb: 64.8 } };
  };
  $("switchModel").click();
  await tick();
  expect(sent).toContainEqual({ type: "select-model", tier: "large", deleteOthers: true });
  expect(row()).toEqual({ tier: "large", canPick: true, canSwitch: false, note: "Now using Large. Freed 65 MB from removed models." });
  expect($("details").textContent).toContain("large");
});

it("follows a download, also after the popup was closed and opened again", async () => {
  await open();
  pick("large");
  select = () => {
    current = models("medium", "downloading", { progress: "Downloading Large" });
    return { kind: "started", progress: "Starting" };
  };
  $("switchModel").click();
  await tick();
  expect(row()).toMatchObject({ tier: "large", canPick: false, canSwitch: false, note: "Starting" });
  await tick(800);
  expect(row().note).toBe("Downloading Large");

  await open();
  expect(row()).toMatchObject({ canPick: false, canSwitch: false, note: "Downloading Large" });
  current = models("large", "ok", { freed_mb: 65 });
  await tick(800);
  expect(row()).toEqual({ tier: "large", canPick: true, canSwitch: false, note: "Now using Large. Freed 65 MB from removed models." });
  expect(count("select-model")).toBe(1);
});

it("shows an error and lets the user try again", async () => {
  await open();
  pick("small");
  select = () => ({ kind: "failed", message: "disk full" });
  $("switchModel").click();
  await tick();
  expect(row()).toEqual({ tier: "small", canPick: true, canSwitch: true, note: "disk full" });
  expect($("modelNote").classList.contains("error")).toBe(true);
});

it("is disabled while offline or blocked, and recovers without reopening", async () => {
  [state, current] = ["offline", null];
  await open();
  expect(row()).toMatchObject({ canPick: false, canSwitch: false, note: expect.stringContaining("Start or update") });
  [state, current] = ["blocked", models("medium")];
  await tick(2000);
  expect(row()).toMatchObject({ canPick: false, canSwitch: false, note: expect.stringContaining("accepts this extension") });
  state = "online";
  await tick(2000);
  expect(row()).toMatchObject({ canPick: true, note: "Installed & active" });
});

const installs = () => sent.filter((m) => m.type === "install-update").map((m) => m.channel);

it("shows both channels as up to date and offers no buttons", async () => {
  await open();
  expect(updateRow("UI")).toMatchObject({ status: "v0.1.0 (up to date)", shown: false });
  expect(updateRow("Model")).toMatchObject({ status: "models-v1 (up to date)", shown: false });
  expect([$<HTMLInputElement>("autoUpdateUI").checked, $<HTMLInputElement>("autoUpdateModel").checked]).toEqual([true, false]);
  expect(sent).toContainEqual({ type: "get-updates", force: false });
  $("checkUpdates").click();
  expect($<HTMLButtonElement>("checkUpdates").disabled).toBe(true);
  await tick();
  expect(sent).toContainEqual({ type: "get-updates", force: true });
  expect($<HTMLButtonElement>("checkUpdates").disabled).toBe(false);
});

it("updates only the UI from its button", async () => {
  found = updates("0.1.1", "models-v1");
  await open();
  expect(updateRow("UI")).toEqual({ status: "Update available: v0.1.1", shown: true, enabled: true });
  expect(updateRow("Model").shown).toBe(false);
  install = () => ({ kind: "failed", message: "no zip" });
  $("updateUI").click();
  await tick();
  expect(installs()).toEqual(["ui"]);
  expect(updateRow("UI")).toEqual({ status: "Update available: v0.1.1. The last try failed: no zip", shown: true, enabled: true });
});

it("updates only the model from its button and follows the download", async () => {
  found = updates("0.1.0", "models-v2");
  await open();
  expect(updateRow("Model")).toEqual({ status: "Update available: models-v2", shown: true, enabled: true });
  expect(updateRow("UI").shown).toBe(false);
  expect(installs()).toEqual([]);
  install = () => {
    current = models("medium", "downloading", { progress: "Downloading 40%" });
    return { kind: "started", progress: "Starting" };
  };
  $("updateModel").click();
  await tick(800);
  expect(updateRow("Model")).toEqual({ status: "Downloading 40%", shown: true, enabled: false });
  [current, found] = [models("medium"), updates("0.1.0", "models-v2", "models-v2")];
  await tick(800);
  expect(updateRow("Model")).toMatchObject({ status: "models-v2 (up to date)", shown: false });
  expect(row()).toMatchObject({ tier: "medium", canPick: true, note: "Installed & active" });
  expect(installs()).toEqual(["models"]);
});

it("stores a toggle and applies it to a known update at once", async () => {
  found = updates("0.1.0", "models-v2");
  await open();
  const before = count("get-updates");
  $("autoUpdateModel").click();
  await tick();
  expect(sent).toContainEqual({ type: "update-settings", patch: { autoUpdateModel: true } });
  // The worker installs during a check. The popup itself must not.
  expect(count("get-updates")).toBe(before + 1);
  expect(installs()).toEqual([]);
});

it("offers no installs while the daemon refuses this extension", async () => {
  state = "blocked";
  found = updates("0.1.1", "models-v2");
  await open();
  expect([updateRow("UI").enabled, updateRow("Model").enabled]).toEqual([false, false]);
});

it("forgets one word at once, and everything after a second press", async () => {
  stored = { rejectedWords: ["hsrd", "itts"] };
  await open();
  const words = () => [...$("keptWords").children].map((li) => li.firstChild!.textContent);
  expect(words()).toEqual(["hsrd", "itts"]);
  $("keptWords").querySelector("button")!.click();
  await tick();
  expect(sent).toContainEqual({ type: "forget", what: ["hsrd"] });
  expect(words()).toEqual(["itts"]);
  expect($("forgetNote").hidden).toBe(true);

  $("forgetAll").click();
  await tick(5000);
  $("forgetAll").click();
  await tick();
  expect(count("forget")).toBe(1);
  forgotten = "unsupported";
  $("forgetAll").click();
  await tick();
  expect(sent).toContainEqual({ type: "forget", what: "all" });
  expect(words()).toEqual([]);
  expect($("forgetNote").textContent).toContain("older version");
});
