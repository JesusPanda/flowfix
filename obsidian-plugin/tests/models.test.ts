// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from "vitest";
import FlowFixPlugin from "../src/main";
import { ModelSwitcher, type SelectOutcome } from "../src/models";
import type { ModelsResponse, ModelStatus, ModelTier } from "../src/protocol";
import * as stub from "./obsidian-stub";

const DISK = { small: 35, medium: 65, large: 250 };
function state(active: ModelTier, status: ModelStatus = "ok", over: Partial<ModelsResponse> = {}): ModelsResponse {
  const tiers = (["small", "medium", "large"] as const).map((id) => ({
    id, label: id, params_m: 1, disk_mb: DISK[id], vram_mb: 1, installed: id === active, active: id === active, description: `About ${id}`,
  }));
  return { active_tier: active, status, progress: "", tiers, ...over };
}
const done = (tier: ModelTier, freed_mb: number): SelectOutcome => ({ kind: "done", reply: { ok: true, active_tier: tier, status: "ok", freed_mb } });

/** `replies` are handed out in order. The last one repeats. */
function rig(replies: (ModelsResponse | null)[], outcome: SelectOutcome = { kind: "started", progress: "Starting" }) {
  const seen: string[] = [];
  const settled = vi.fn();
  const api = {
    getModels: vi.fn(async () => (replies.length > 1 ? replies.shift()! : replies[0]!)),
    selectModel: vi.fn(async () => outcome),
  };
  const switcher: ModelSwitcher = new ModelSwitcher(api, () => void seen.push(switcher.view().status), settled, 0);
  return { switcher, api, seen, settled };
}
async function switchTo(r: ReturnType<typeof rig>, tier: ModelTier): Promise<string | null> {
  await r.switcher.refresh();
  r.switcher.pick(tier);
  return r.switcher.apply();
}

describe("switcher", () => {
  it("offers a switch only after another tier is picked", async () => {
    const { switcher, api } = rig([state("medium")]);
    expect(switcher.view()).toMatchObject({ tier: "medium", canPick: false, canSwitch: false, status: "Checking…" });
    await switcher.refresh();
    expect(switcher.view()).toMatchObject({ canPick: true, canSwitch: false, status: "Installed & active", description: "About medium" });
    expect(await switcher.apply()).toBeNull();
    switcher.pick("large");
    expect(switcher.view()).toMatchObject({ tier: "large", canSwitch: true, description: "About large" });
    expect(switcher.view().status).toBe("Downloads about 250 MB. Switching deletes unused models automatically.");
    expect(switcher.view(true)).toMatchObject({ canPick: false, canSwitch: false });
    expect(api.selectModel).not.toHaveBeenCalled();
  });

  it("finishes at once on 200", async () => {
    const r = rig([state("medium"), state("large")], done("large", 64.8));
    expect(await switchTo(r, "large")).toBe("Now using Large. Freed 65 MB from removed models.");
    expect(r.api.selectModel).toHaveBeenCalledWith("large", true);
    expect(r.api.getModels).toHaveBeenCalledTimes(2);
    expect(r.switcher.view()).toMatchObject({ tier: "large", canPick: true, canSwitch: false, busy: false });
    expect(r.settled).toHaveBeenCalledTimes(1);
  });

  it("follows a 202 to the end and shows live progress", async () => {
    const r = rig([
      state("medium"),
      state("medium", "downloading", { progress: "Downloading 40%" }),
      null,
      state("medium", "loading"),
      state("large", "cleaning"),
      state("large", "ok", { freed_mb: 64.8 }),
    ]);
    expect(await switchTo(r, "large")).toBe("Now using Large. Freed 65 MB from removed models.");
    expect(r.seen.slice(2)).toEqual([
      "Switching…", "Starting", "Downloading 40%", "Switching…", "Deleting unused models…",
      "Now using Large. Freed 65 MB from removed models.",
    ]);
    expect(r.settled).toHaveBeenCalledTimes(1);
  });

  it("shows why a switch failed and allows another try", async () => {
    const r = rig([state("medium"), state("medium", "downloading"), state("medium", "error", { progress: "No network" })]);
    expect(await switchTo(r, "large")).toBe("No network");
    expect(r.switcher.view()).toMatchObject({ tier: "large", canSwitch: true, isError: true, status: "No network" });
    expect(r.settled).toHaveBeenCalledTimes(1);
  });

  it.each<[string, (ModelsResponse | null)[], SelectOutcome, RegExp]>([
    ["is refused", [state("medium")], { kind: "failed", message: "disk full" }, /^disk full$/],
    ["is accepted but never starts", [state("medium")], { kind: "started", progress: "" }, /still using Medium/],
    ["loses the daemon", [state("medium"), null], { kind: "started", progress: "" }, /stopped answering/],
    ["meets another switch", [state("medium"), state("medium", "loading"), state("small")], { kind: "busy" }, /already in progress/],
    ["meets the same switch", [state("medium"), state("medium", "loading"), state("large")], { kind: "busy" }, /^Now using Large\.$/],
  ])("reports a switch that %s", async (_name, replies, outcome, message) => {
    expect(await switchTo(rig(replies, outcome), "large")).toMatch(message);
  });

  it("picks up a switch that was started elsewhere", async () => {
    const r = rig([state("medium", "downloading", { progress: "Downloading 10%" }), state("small")]);
    await r.switcher.refresh();
    expect(r.seen[0]).toBe("Downloading 10%");
    expect(r.switcher.view()).toMatchObject({ tier: "small", status: "Now using Small.", busy: false });
    expect(r.api.selectModel).not.toHaveBeenCalled();
  });

  it("forgets an old result once another model runs", async () => {
    const r = rig([state("medium"), state("large"), state("small")], done("large", 0));
    await switchTo(r, "large");
    await r.switcher.refresh();
    expect(r.switcher.view()).toMatchObject({ tier: "small", status: "Installed & active" });
  });
});

describe("settings row", () => {
  let models: ModelsResponse | null;
  let select: () => { status: number; json: unknown };
  const app = {
    vault: { getName: () => "V", getMarkdownFiles: () => [], on: () => ({}) },
    metadataCache: { getFileCache: () => null, on: () => ({}) },
    workspace: { onLayoutReady: () => {} },
  };

  beforeEach(() => {
    stub.requests.length = stub.notices.length = 0;
    models = state("medium");
    stub.setResponder((url) => {
      if (!models) throw new Error("net::ERR_CONNECTION_REFUSED");
      if (url.endsWith("/health")) {
        return { status: 200, json: { status: "ok", model: models.active_tier, device: "cpu", vram_mb: null, ready: true, version: "1" } };
      }
      if (url.endsWith("/models")) return { status: 200, json: models };
      return url.endsWith("/models/select") ? select() : { status: 200, json: { ok: true } };
    });
  });

  async function open() {
    const plugin = new (FlowFixPlugin as any)(app) as FlowFixPlugin & stub.Plugin;
    await plugin.onload();
    await plugin.client.reconnect();
    const group = plugin.tabs[0].getSettingDefinitions().find((d: any) => d.heading === "Connection");
    const row = new stub.Setting();
    const close = group.items.find((d: any) => d.name === "Model size").render(row);
    const pick = (tier: ModelTier) => {
      row.selectEl.value = tier;
      row.selectEl.dispatchEvent(new Event("change"));
    };
    const posts = () => stub.requests.filter((r) => r.url.endsWith("/models/select"));
    return { plugin, row, close, pick, posts };
  }

  it("shows the active tier, and downloads only when the button is pressed", async () => {
    const { plugin, row, pick, posts } = await open();
    await vi.waitFor(() => expect(row.descEl.textContent).toBe("About mediumInstalled & active"));
    expect([...row.selectEl.options].map((o) => o.text)).toEqual([
      "Small (17M — Low RAM)", "Medium (32M — Recommended)", "Large (125M — Max Accuracy)",
    ]);
    expect([row.selectEl.value, row.selectEl.disabled, row.buttonEl.disabled]).toEqual(["medium", false, true]);

    pick("large");
    expect(row.buttonEl.disabled).toBe(false);
    expect(row.descEl.textContent).toContain("Downloads about 250 MB");
    expect(posts()).toEqual([]);

    select = () => {
      models = state("large");
      return { status: 200, json: { ok: true, active_tier: "large", status: "ok", deleted_tiers: ["medium"], freed_mb: 64.8 } };
    };
    row.buttonEl.click();
    expect([row.selectEl.disabled, row.buttonEl.disabled, row.buttonEl.textContent]).toEqual([true, true, "Switching…"]);
    await vi.waitFor(() => expect(stub.notices).toEqual(["FlowFix: Now using Large. Freed 65 MB from removed models."]));
    expect(JSON.parse(posts()[0]!.body!)).toEqual({ tier: "large", delete_others: true });
    await vi.waitFor(() => expect(plugin.status.ariaLabel).toContain("large · 0 fixes"));
    expect(plugin.status.textContent).toBe("FlowFix");
    expect([row.selectEl.value, row.buttonEl.disabled]).toEqual(["large", true]);
    plugin.onunload();
  });

  it("follows a download and still reports it after the settings were closed", async () => {
    const { plugin, row, close, pick } = await open();
    await vi.waitFor(() => expect(row.selectEl.disabled).toBe(false));
    pick("small");
    select = () => {
      models = state("medium", "downloading", { progress: "Downloading Small…" });
      return { status: 202, json: { ok: true, active_tier: "medium", status: "downloading", progress: "Downloading Small…" } };
    };
    row.buttonEl.click();
    await vi.waitFor(() => expect(row.descEl.textContent).toContain("Downloading Small…"));
    close();
    models = state("small", "ok", { freed_mb: 65 });
    await vi.waitFor(() => expect(stub.notices).toEqual(["FlowFix: Now using Small. Freed 65 MB from removed models."]), 3000);
    plugin.onunload();
  });

  it("is disabled while the daemon is offline and recovers with it", async () => {
    models = null;
    const { plugin, row } = await open();
    await vi.waitFor(() => expect(row.descEl.textContent).toContain("Start or update the FlowFix daemon"));
    expect([row.selectEl.value, row.selectEl.disabled, row.buttonEl.disabled]).toEqual(["medium", true, true]);
    models = state("small");
    await plugin.client.reconnect();
    await vi.waitFor(() => expect([row.selectEl.value, row.selectEl.disabled]).toEqual(["small", false]));
    plugin.onunload();
  });
});
