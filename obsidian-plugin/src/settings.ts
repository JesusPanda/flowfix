import { Notice, PluginSettingTab, type Setting, type SettingDefinition, type SettingDefinitionItem } from "obsidian";
import { DEFAULT_SETTINGS, isLoopbackUrl, type FlowFixSettings } from "./config";
import type FlowFixPlugin from "./main";
import { isTier, ModelSwitcher, TIERS } from "./models";
import { type Channel, daemonStatus } from "./updates";

/** How long a second press still confirms. */
const CONFIRM_MS = 4000;

type Key = Extract<keyof FlowFixSettings, string>;

const probability = (key: Key, name: string, desc: string, visible: () => boolean): SettingDefinition<Key> => ({
  name,
  desc,
  visible,
  control: { type: "slider", key, min: 0.5, max: 1, step: 0.01, defaultValue: DEFAULT_SETTINGS[key] as number },
});

export class FlowFixSettingTab extends PluginSettingTab {
  /** Lives as long as the plugin, so a download goes on and reports back after the settings are closed. */
  readonly models: ModelSwitcher;
  private paintModel: (() => void) | null = null;
  private readonly updatePaints = new Set<() => void>();
  private daemonKey = "";

  constructor(private readonly plugin: FlowFixPlugin) {
    super(plugin.app, plugin);
    this.models = new ModelSwitcher(
      plugin.client,
      () => {
        this.paintModel?.();
        // A model update reports its progress through the switcher.
        this.paintUpdates();
      },
      () => plugin.client.reconnect(),
    );
  }

  /** Called on every change of the client, which includes every correction. */
  onDaemonChange(): void {
    const { state, health } = this.plugin.client;
    // `connecting` is brief and says nothing yet.
    if (!this.paintModel || state === "connecting") return;
    const key = JSON.stringify([state, health?.model, health?.instance_id]);
    if (key === this.daemonKey) return;
    this.daemonKey = key;
    void this.models.refresh();
  }

  paintUpdates(): void {
    for (const paint of this.updatePaints) paint();
  }

  override getSettingDefinitions(): SettingDefinitionItem<Key>[] {
    const s = (): FlowFixSettings => this.plugin.settings;
    return [
      {
        name: "Fix typos as you type",
        desc: "Turn all corrections on or off.",
        control: { type: "toggle", key: "enabled" },
      },
      {
        type: "group",
        heading: "Connection",
        items: [
          {
            name: "Daemon address",
            desc: "Where the FlowFix daemon runs. Must be on this computer, because it receives what you type.",
            control: {
              type: "text",
              key: "daemonUrl",
              placeholder: DEFAULT_SETTINGS.daemonUrl,
              validate: (value: string) =>
                isLoopbackUrl(value) ? undefined : "Use an address on this computer, such as http://127.0.0.1:8765",
            },
          },
          {
            name: "Check connection",
            desc: this.plugin.describeDaemon(),
            action: () => void this.checkConnection(),
          },
          {
            name: "Model size",
            desc: "Larger models are more accurate and use more memory.",
            aliases: ["small", "medium", "large", "download"],
            render: (setting) => this.renderModel(setting),
          },
        ],
      },
      {
        type: "group",
        heading: "Updates",
        items: [
          {
            name: "Auto-update software",
            desc: "Installs software updates automatically without re-downloading models.",
            control: { type: "toggle", key: "autoUpdateUI" },
          },
          {
            name: "Auto-update model",
            desc: "Automatically downloads new model releases for your active tier.",
            control: { type: "toggle", key: "autoUpdateModel" },
          },
          { name: "Software", render: (setting) => this.renderUpdate(setting, "ui", "Update software") },
          { name: "Model", render: (setting) => this.renderUpdate(setting, "models", "Update model") },
          { name: "Daemon", render: (setting) => this.renderDaemon(setting) },
          { name: "Check for updates", render: (setting) => this.renderCheck(setting) },
        ],
      },
      {
        type: "group",
        heading: "What to fix",
        items: [
          {
            name: "Fix misspelled words",
            desc: "Words that do not exist, such as “teh” or “becuase”.",
            control: { type: "toggle", key: "fixNonWords" },
          },
          probability("nonWordThreshold", "Confidence for misspelled words", "Raise this if you see wrong fixes.", () => s().fixNonWords),
          {
            name: "Fix wrong words",
            desc: "Real words that do not fit the sentence, such as “a world document” for “a word document”.",
            control: { type: "toggle", key: "fixRealWords" },
          },
          probability("realWordThreshold", "Confidence for wrong words", "Kept high, because the word you typed is spelled correctly.", () => s().fixRealWords),
          {
            name: "Words to look back",
            desc: "How many earlier words to check again once you have typed what follows them.",
            visible: () => s().fixRealWords,
            control: { type: "slider", key: "delayedWords", min: 0, max: 3, step: 1, defaultValue: DEFAULT_SETTINGS.delayedWords },
          },
        ],
      },
      {
        type: "group",
        heading: "What to leave alone",
        items: [
          {
            name: "Protect names",
            desc: "Leave capitalized words alone, except at the start of a sentence.",
            control: { type: "toggle", key: "protectProperNames" },
          },
          {
            name: "Fix obvious typos in single names",
            desc: "Allow a fix when a lone capitalized word is not a real word and FlowFix is almost certain. Full names are never changed.",
            visible: () => s().protectProperNames,
            control: { type: "toggle", key: "fixObviousNameTypos" },
          },
          probability("properNameThreshold", "Confidence for names", "How certain FlowFix must be before it changes a capitalized word.", () => s().protectProperNames && s().fixObviousNameTypos),
          {
            name: "Words to ignore",
            desc: "One per line, or separated by commas. FlowFix never changes these.",
            control: { type: "textarea", key: "ignoreList", rows: 4 },
          },
          {
            name: "Learn names from this vault",
            desc: "Send note titles, aliases, tags and headings to the daemon so it recognizes them.",
            control: { type: "toggle", key: "syncVault" },
          },
          {
            name: "Learn from my edits",
            desc: "Remember words you keep by undoing a fix, and typos you correct yourself. Turn this off if you often delete things without meaning anything by it.",
            aliases: ["remember", "backspace", "undo"],
            control: { type: "toggle", key: "learnFromEdits" },
          },
        ],
      },
      {
        type: "list",
        heading: "Words you kept",
        emptyState: "While FlowFix learns from your edits, words you keep by undoing a fix appear here and are not changed again.",
        items: s().rejectedWords.map((word) => ({ name: word, id: word, searchable: false })),
        onDelete: (index) => {
          const word = s().rejectedWords[index];
          if (word !== undefined) void this.forget([word]);
        },
      },
      {
        name: "Forget everything",
        desc: "Clear the list above and everything the daemon learned from your edits, here and in Chrome. “Words to ignore” stay.",
        aliases: ["reset", "clear", "learned"],
        render: (setting) => this.renderForget(setting),
      },
      {
        name: "Highlight fixes",
        desc: "Briefly mark each corrected word. Hover over a corrected word to see what you typed.",
        control: { type: "toggle", key: "highlightFixes" },
      },
    ];
  }

  override async setControlValue(key: string, value: unknown): Promise<void> {
    const before = this.plugin.settings.daemonUrl;
    Object.assign(this.plugin.settings, { [key]: value });
    await this.plugin.saveSettings();
    if (this.plugin.settings.daemonUrl !== before) void this.checkConnection();
    this.refreshDomState();
    if (key === "ignoreList" || key === "syncVault") this.plugin.requestVocabSync();
    // An update that is already known does not have to wait for the next check.
    if ((key === "autoUpdateUI" || key === "autoUpdateModel") && value) void this.plugin.updates.check();
  }

  /** Picking a size only shows what it means. The button starts the download. */
  private renderModel(setting: Setting): () => void {
    const desc = setting.descEl;
    desc.empty();
    const about = desc.createDiv();
    const status = desc.createDiv({ cls: "flowfix-model-status", attr: { role: "status" } });
    const paints: ((view: ReturnType<ModelSwitcher["view"]>) => void)[] = [];

    setting.addDropdown((dropdown) => {
      for (const [tier, { label }] of Object.entries(TIERS)) dropdown.addOption(tier, label);
      dropdown.onChange((value) => {
        if (isTier(value)) this.models.pick(value);
      });
      paints.push((view) => dropdown.setValue(view.tier).setDisabled(!view.canPick));
    });
    setting.addButton((button) => {
      button.setCta().onClick(() => void this.switchModel());
      paints.push((view) => button.setButtonText(view.busy ? "Switching…" : "Switch model").setDisabled(!view.canSwitch));
    });

    const paint = (): void => {
      const view = this.models.view();
      about.setText(view.description || "Larger models are more accurate and use more memory.");
      // It is a live region: writing the same text again would make screen readers repeat it.
      if (status.textContent !== view.status) status.setText(view.status);
      status.toggleClass("is-error", view.isError);
      for (const update of paints) update(view);
    };
    this.paintModel = paint;
    paint();
    void this.models.refresh();
    return () => {
      // The next render may already have taken over.
      if (this.paintModel === paint) this.paintModel = null;
    };
  }

  private renderUpdate(setting: Setting, channel: Channel, action: string): () => void {
    const { updates } = this.plugin;
    setting.descEl.empty();
    const status = setting.descEl.createDiv({ cls: "flowfix-model-status", attr: { role: "status" } });
    let paintButton = (): void => {};
    setting.addButton((button) => {
      button.setCta().onClick(() => void updates.install(channel));
      paintButton = () => {
        const { busy, canInstall } = updates.view(channel);
        button.setButtonText(busy ? "Updating…" : action).setDisabled(!canInstall);
      };
    });
    return this.keepPainted(() => {
      const view = updates.view(channel);
      if (status.textContent !== view.status) status.setText(view.status);
      status.toggleClass("is-error", view.isError);
      paintButton();
    });
  }

  private renderDaemon(setting: Setting): () => void {
    const { client, updates } = this.plugin;
    return this.keepPainted(() => void setting.descEl.setText(daemonStatus(updates.updates, client.health?.version)));
  }

  private renderCheck(setting: Setting): () => void {
    const { updates } = this.plugin;
    const status = setting.descEl;
    let paintButton = (): void => {};
    setting.addButton((button) => {
      button.onClick(() => void updates.check(true));
      paintButton = () => void button.setButtonText(updates.isChecking ? "Checking…" : "Check now").setDisabled(updates.isChecking);
    });
    return this.keepPainted(() => {
      const { checked_at, error } = updates.updates ?? {};
      status.setText(error ?? (checked_at ? `Last checked ${new Date(checked_at).toLocaleString()}` : "Not checked yet"));
      paintButton();
    });
  }

  private keepPainted(paint: () => void): () => void {
    this.updatePaints.add(paint);
    paint();
    return () => void this.updatePaints.delete(paint);
  }

  /** There is no way back, so it takes a second press. */
  private renderForget(setting: Setting): () => void {
    let timer: number | undefined;
    setting.addButton((button) => {
      const reset = (): void => {
        window.clearTimeout(timer);
        timer = undefined;
        button.setButtonText("Forget everything");
      };
      reset();
      button.onClick(() => {
        if (timer === undefined) {
          button.setButtonText("Press again to forget");
          timer = window.setTimeout(reset, CONFIRM_MS);
          return;
        }
        reset();
        void this.forget("all");
      });
    });
    return () => window.clearTimeout(timer);
  }

  private async forget(what: "all" | string[]): Promise<void> {
    const done = this.plugin.forget(what);
    // The list is already shorter, while the daemon may take a while to answer.
    this.update();
    await done;
  }

  private async switchModel(): Promise<void> {
    const message = await this.models.apply();
    if (message) new Notice(`FlowFix: ${message}`);
  }

  private async checkConnection(): Promise<void> {
    await this.plugin.client.reconnect();
    new Notice(this.plugin.describeDaemon());
    this.update();
  }
}
