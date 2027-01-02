import {
  debounce,
  getAllTags,
  Notice,
  parseFrontMatterAliases,
  Plugin,
  requestUrl,
  type Editor,
  type TFile,
} from "obsidian";
import type { EditorView } from "@codemirror/view";
import { DaemonClient, type Transport } from "./client";
import { normalizeSettings, parseWordList, type FlowFixSettings } from "./config";
import { createFlowFixEditor } from "./editor";
import { Memory } from "./memory";
import { forgetProblem } from "./protocol";
import { reloadPlugin, writePluginFiles } from "./self-update";
import { FlowFixSettingTab } from "./settings";
import { UpdateController, type InstallOutcome } from "./updates";
import { collectVocab, type NoteTerms } from "./vocab";

const VOCAB_DEBOUNCE_MS = 10_000;

/** `requestUrl` is not subject to CORS, so the daemon can refuse every web page's Origin. */
const transport: Transport = async (method, url, body) => {
  const response = await requestUrl({ url, method, body, contentType: "application/json", throw: false });
  let json: unknown = null;
  try {
    json = response.json;
  } catch {
    // Not JSON. The caller treats null as an invalid reply.
  }
  return { status: response.status, json };
};

export default class FlowFixPlugin extends Plugin {
  declare settings: FlowFixSettings;
  client!: DaemonClient;
  updates!: UpdateController;
  private readonly memory = new Memory();
  private statusBar!: HTMLElement;
  private statusDot!: HTMLElement;
  private settingTab: FlowFixSettingTab | null = null;
  private fixCount = 0;
  private lastVocab = "";
  requestVocabSync: () => void = () => {};

  override async onload(): Promise<void> {
    this.settings = normalizeSettings(await this.loadData());
    this.applySettings();

    this.statusBar = this.addStatusBarItem();
    this.statusBar.addClass("flowfix-status", "mod-clickable");
    this.statusDot = document.createElement("span");
    this.statusDot.className = "flowfix-dot is-off";
    const label = document.createElement("span");
    label.textContent = "FlowFix";
    this.statusBar.append(this.statusDot, label);
    this.registerDomEvent(this.statusBar, "click", () => void this.toggle());

    this.client = new DaemonClient(
      transport,
      () => this.settings.daemonUrl,
      () => {
        this.renderStatus();
        this.settingTab?.onDaemonChange();
      },
      () => {
        // The daemon may have restarted with nothing loaded.
        this.lastVocab = "";
        void this.syncVocab();
        void this.updates.check();
      },
    );
    this.requestVocabSync = debounce(() => void this.syncVocab(), VOCAB_DEBOUNCE_MS, true);

    const plugin = this;
    const editor = createFlowFixEditor({
      get settings() {
        return plugin.settings;
      },
      memory: this.memory,
      daemon: this.client,
      onFixed: (count) => {
        this.fixCount += count;
        this.renderStatus();
      },
      onRejected: (typed, newWord) => {
        this.fixCount = Math.max(0, this.fixCount - 1);
        this.renderStatus();
        if (!newWord) return;
        this.settings.rejectedWords.push(typed);
        void this.saveSettings();
      },
    });
    this.registerEditorExtension(editor.extension);

    this.addCommand({
      id: "undo-last-fix",
      name: "Undo last fix",
      editorCheckCallback: (checking: boolean, target: Editor) => {
        // Obsidian exposes the CodeMirror view here but does not type it.
        const view = (target as Editor & { cm?: EditorView }).cm;
        if (!view) return false;
        if (!checking) editor.undoLast(view);
        return true;
      },
    });
    this.addCommand({ id: "toggle", name: "Turn corrections on or off", callback: () => void this.toggle() });
    this.settingTab = new FlowFixSettingTab(this);
    this.addSettingTab(this.settingTab);
    this.updates = new UpdateController(
      {
        version: this.manifest.version,
        auto: () => ({ ui: this.settings.autoUpdateUI, models: this.settings.autoUpdateModel }),
        loadAttempts: () => this.settings.updateAttempts,
        saveAttempts: (updateAttempts) => {
          this.settings.updateAttempts = updateAttempts;
          return this.saveSettings();
        },
        getUpdates: (force) => this.client.getUpdates(this.manifest.version, force),
        install: (channel) => (channel === "ui" ? this.installUI() : this.client.installUpdate("model")),
        notify: (text) => void new Notice(text),
      },
      () => this.settingTab?.paintUpdates(),
      this.settingTab.models,
    );

    // Wait for the vault index, or every existing note would count as a change.
    this.app.workspace.onLayoutReady(() => {
      this.client.start();
      this.updates.start();
      this.registerEvent(this.app.metadataCache.on("changed", () => this.requestVocabSync()));
      this.registerEvent(this.app.vault.on("rename", () => this.requestVocabSync()));
      this.registerEvent(this.app.vault.on("delete", () => this.requestVocabSync()));
    });
    this.renderStatus();
  }

  override onunload(): void {
    this.updates.stop();
    this.settingTab?.models.stop();
    this.client.stop();
  }

  async saveSettings(): Promise<void> {
    // Normalizing in place keeps every holder of this object up to date.
    Object.assign(this.settings, normalizeSettings(this.settings));
    this.applySettings();
    this.renderStatus();
    await this.saveData(this.settings);
  }

  /** Let FlowFix fix these words again, or drop everything it learned from the user's edits. */
  async forget(what: "all" | string[]): Promise<void> {
    if (what === "all") this.memory.clear();
    this.settings.rejectedWords = what === "all" ? [] : this.settings.rejectedWords.filter((word) => !what.includes(word));
    await this.saveSettings();
    const problem = forgetProblem(await this.client.forget(what));
    if (problem) new Notice(`FlowFix: ${problem}`);
    else if (what === "all") new Notice("FlowFix forgot everything it learned from your edits");
  }

  /** One line for the settings tab and the connection notice. */
  describeDaemon(): string {
    const { state, health, latencyMs } = this.client;
    if (state === "offline") return "FlowFix is offline. Start the daemon, then check again.";
    if (state === "connecting") return "Connecting…";
    const parts = [health?.model, health?.device];
    if (health?.vram_mb) parts.push(`${Math.round(health.vram_mb)} MB GPU memory`);
    if (latencyMs !== null) parts.push(`${Math.round(latencyMs)} ms`);
    return `${state === "loading" ? "Loading model" : "Connected"}: ${parts.filter(Boolean).join(", ")}`;
  }

  private async installUI(): Promise<InstallOutcome> {
    const outcome = await this.client.installUpdate("ui_obsidian");
    if (outcome.kind !== "done") return outcome;
    try {
      await writePluginFiles(this.app, this.manifest, outcome.reply);
    } catch (error) {
      return { kind: "failed", message: error instanceof Error ? error.message : String(error) };
    }
    const reloaded = await reloadPlugin(this.app, this.manifest.id);
    return { kind: "done", reply: { ...outcome.reply, reload_required: !reloaded } };
  }

  private async toggle(): Promise<void> {
    this.settings.enabled = !this.settings.enabled;
    await this.saveSettings();
  }

  private applySettings(): void {
    this.memory.setIgnored(parseWordList(this.settings.ignoreList));
    this.memory.setRejectedWords(this.settings.rejectedWords);
  }

  private renderStatus(): void {
    if (!this.statusBar || !this.statusDot || !this.client) return;
    const { state, health, latencyMs } = this.client;
    const isOn = this.settings.enabled && state === "online";
    const isLoading = this.settings.enabled && (state === "connecting" || state === "loading");

    this.statusDot.classList.toggle("is-on", isOn);
    this.statusDot.classList.toggle("is-loading", isLoading);
    this.statusDot.classList.toggle("is-off", !isOn && !isLoading);
    this.statusBar.toggleClass("is-inactive", !isOn);

    let detail: string;
    if (!this.settings.enabled) {
      detail = "FlowFix: off — Click to turn on";
    } else if (state === "online") {
      const modelName = (health?.model ?? "ready").split(/[\\/]/).pop() || "ready";
      const parts = [modelName];
      if (latencyMs !== null) parts.push(`${Math.round(latencyMs)} ms`);
      parts.push(this.fixCount === 1 ? "1 fix" : `${this.fixCount} fixes`);
      detail = `FlowFix (${parts.join(" · ")}) — Click to turn off`;
    } else {
      const label = state === "connecting" ? "connecting…" : state === "loading" ? "loading model…" : "offline";
      detail = `FlowFix: ${label} — Click to turn off`;
    }
    this.statusBar.ariaLabel = detail;
  }

  private async syncVocab(): Promise<void> {
    if (!this.client.available) return;
    const files = this.settings.syncVault ? this.app.vault.getMarkdownFiles() : [];
    const vocab = await collectVocab(
      this.app.vault.getName(),
      this.notes(files),
      parseWordList(this.settings.ignoreList),
      () => new Promise((resolve) => window.setTimeout(resolve, 0)),
    );
    const snapshot = JSON.stringify(vocab);
    if (snapshot !== this.lastVocab && (await this.client.syncVocab(vocab))) this.lastVocab = snapshot;
  }

  private *notes(files: TFile[]): Generator<NoteTerms> {
    for (const file of files) {
      const cache = this.app.metadataCache.getFileCache(file);
      yield {
        title: file.basename,
        aliases: parseFrontMatterAliases(cache?.frontmatter ?? null) ?? [],
        tags: (cache && getAllTags(cache)) ?? [],
        headings: cache?.headings?.map((h) => h.heading) ?? [],
      };
    }
  }
}
