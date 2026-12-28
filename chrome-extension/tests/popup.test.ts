import { readFileSync } from "node:fs";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { DaemonState, PopupMessage } from "../src/messages";
import type { ModelsResponse, ModelTier, SelectOutcome } from "../src/shared";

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
  [sent, state, current] = [[], "online", models("medium")];
  vi.stubGlobal("chrome", {
    runtime: {
      sendMessage: async (message: PopupMessage) => {
        sent.push(message);
        if (message.type === "models") return current;
        if (message.type === "select-model") return select();
        return { state, health: { model: current?.active_tier ?? "", device: "cpu" }, latencyMs: null, fixCount: 0 };
      },
    },
    storage: { local: { get: async () => ({}) } },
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
