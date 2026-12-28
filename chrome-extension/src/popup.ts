import { DEFAULT_SETTINGS, isSiteOn, normalizeSettings, siteToggle, type Settings } from "./config";
import type { PopupMessage, Status } from "./messages";
import { ModelSwitcher, TIERS, type ModelsResponse, type ModelTier, type SelectOutcome } from "./shared";

const $ = <T extends HTMLElement = HTMLElement>(id: string): T => document.getElementById(id) as T;
const send = <T>(message: PopupMessage): Promise<T | null> => chrome.runtime.sendMessage(message);

const TOGGLES = ["enabled", "fixNonWords", "fixRealWords", "protectProperNames", "fixObviousNameTypos", "highlightFixes"] as const;
const SLIDERS = ["nonWordThreshold", "realWordThreshold", "properNameThreshold", "delayedWords"] as const;
const POLL_MS = 2000;

let settings: Settings = DEFAULT_SETTINGS;
/** null on pages extensions cannot run on, such as the settings of Chrome itself. */
let site: string | null = null;

const models = new ModelSwitcher(
  {
    getModels: () => send<ModelsResponse>({ type: "models" }).catch(() => null),
    selectModel: async (tier, deleteOthers = true) =>
      (await send<SelectOutcome>({ type: "select-model", tier, deleteOthers }).catch(() => null)) ??
      // The worker was stopped before it could answer. The daemon has the request, so see what it does.
      { kind: "started", progress: "" },
  },
  renderModel,
  () => refreshStatus(true),
);
/** Changes when the daemon comes, goes or loads another model. */
let daemonKey = "";

async function update(patch: Partial<Settings>): Promise<void> {
  settings = { ...settings, ...patch };
  render();
  settings = (await send<Settings>({ type: "update-settings", patch })) ?? settings;
  render();
}

function render(): void {
  for (const key of TOGGLES) $<HTMLInputElement>(key).checked = settings[key];
  for (const key of SLIDERS) {
    $<HTMLInputElement>(key).value = String(settings[key]);
    showSlider(key, settings[key]);
  }
  for (const el of document.querySelectorAll<HTMLElement>("[data-needs]")) {
    el.hidden = !el.dataset.needs!.split(" ").every((key) => settings[key as keyof Settings]);
  }

  $("options").classList.toggle("dimmed", !settings.enabled);
  $<HTMLInputElement>("siteOn").checked = site !== null && isSiteOn(settings, site);
  $<HTMLInputElement>("siteOn").disabled = site === null || !settings.enabled;
  $("siteName").textContent = site ? `Fix typos on ${site}` : "FlowFix cannot run on this page";
  $<HTMLSelectElement>("siteMode").value = settings.siteMode;

  const ignore = $<HTMLTextAreaElement>("ignoreList");
  if (document.activeElement !== ignore) ignore.value = settings.ignoreList;
  $("kept").hidden = !settings.rejectedWords.length;
  $("keptWords").replaceChildren(
    ...settings.rejectedWords.map((word) => {
      const item = document.createElement("li");
      const button = document.createElement("button");
      button.textContent = "×";
      button.ariaLabel = `Allow fixes for ${word} again`;
      button.addEventListener("click", () => void update({ rejectedWords: settings.rejectedWords.filter((w) => w !== word) }));
      item.append(word, button);
      return item;
    }),
  );
}

function showSlider(key: (typeof SLIDERS)[number], value: number): void {
  $(`${key}Value`).textContent = key === "delayedWords" ? String(value) : `${Math.round(value * 100)}%`;
}

function renderStatus(status: Status | null): void {
  const state = status?.state ?? "offline";
  const health = status?.health;
  document.body.dataset.state = state;
  $("state").textContent = { online: "Online", connecting: "Connecting…", loading: "Loading model…", offline: "Offline", blocked: "Blocked" }[state];
  // A local checkpoint is reported by its full path. The folder name is the useful part.
  const model = health?.model.split(/[\\/]/).filter(Boolean).pop();
  const parts = [model, health?.device, status?.latencyMs != null ? `${Math.round(status.latencyMs)} ms` : null];
  $("details").textContent = state === "online" || state === "loading" ? parts.filter(Boolean).join(" · ") : "";
  $("offlineHelp").hidden = state !== "offline";
  $("blockedHelp").hidden = state !== "blocked";
  $("origin").textContent = location.origin;
  const count = status?.fixCount ?? 0;
  $("fixCount").textContent = count === 1 ? "1 fix this session" : `${count} fixes this session`;
}

function renderModel(): void {
  const view = models.view(document.body.dataset.state === "blocked");
  const select = $<HTMLSelectElement>("modelTier");
  select.value = view.tier;
  select.title = view.description;
  select.disabled = !view.canPick;
  $<HTMLButtonElement>("switchModel").disabled = !view.canSwitch;
  $("model").ariaBusy = String(view.busy);
  const note = $("modelNote");
  // It is a live region: writing the same text again would make screen readers repeat it.
  if (note.textContent !== view.status) note.textContent = view.status;
  note.classList.toggle("error", view.isError);
}

async function refreshStatus(recheck: boolean): Promise<void> {
  const status = await send<Status>({ type: "status", recheck });
  renderStatus(status);
  renderModel();
  const key = JSON.stringify([status?.state, status?.health?.model, status?.health?.instance_id]);
  if (key === daemonKey) return;
  daemonKey = key;
  void models.refresh();
}

async function start(): Promise<void> {
  const [stored, [tab]] = await Promise.all([
    chrome.storage.local.get("settings"),
    chrome.tabs.query({ active: true, currentWindow: true }),
  ]);
  settings = normalizeSettings(stored.settings);
  if (tab?.url && /^(?:https?|file):/.test(tab.url)) site = new URL(tab.url).hostname || null;
  render();
  $("modelTier").append(...Object.entries(TIERS).map(([tier, { short }]) => new Option(short, tier)));
  renderModel();

  for (const key of TOGGLES) $(key).addEventListener("change", (e) => void update({ [key]: (e.target as HTMLInputElement).checked }));
  for (const key of SLIDERS) {
    $(key).addEventListener("input", (e) => showSlider(key, Number((e.target as HTMLInputElement).value)));
    $(key).addEventListener("change", (e) => void update({ [key]: Number((e.target as HTMLInputElement).value) }));
  }
  $("siteOn").addEventListener("change", (e) => {
    if (site) void update(siteToggle(settings, site, (e.target as HTMLInputElement).checked));
  });
  $("siteMode").addEventListener("change", (e) => void update({ siteMode: (e.target as HTMLSelectElement).value as Settings["siteMode"] }));
  // Closing the popup does not fire `change`, so save while typing.
  $("ignoreList").addEventListener("input", (e) => void update({ ignoreList: (e.target as HTMLTextAreaElement).value }));
  $("modelTier").addEventListener("change", (e) => models.pick((e.target as HTMLSelectElement).value as ModelTier));
  $("switchModel").addEventListener("click", () => void models.apply());
  $("recheck").addEventListener("click", () => void refreshStatus(true));

  await refreshStatus(true);
  setInterval(() => void refreshStatus(document.body.dataset.state !== "online"), POLL_MS);
}

void start();
