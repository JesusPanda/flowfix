import { Notice, PluginSettingTab, type SettingDefinition, type SettingDefinitionItem } from "obsidian";
import { DEFAULT_SETTINGS, isLoopbackUrl, type FlowFixSettings } from "./config";
import type FlowFixPlugin from "./main";

type Key = Extract<keyof FlowFixSettings, string>;

const probability = (key: Key, name: string, desc: string, visible: () => boolean): SettingDefinition<Key> => ({
  name,
  desc,
  visible,
  control: { type: "slider", key, min: 0.5, max: 1, step: 0.01, defaultValue: DEFAULT_SETTINGS[key] as number },
});

export class FlowFixSettingTab extends PluginSettingTab {
  constructor(private readonly plugin: FlowFixPlugin) {
    super(plugin.app, plugin);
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
        ],
      },
      {
        type: "list",
        heading: "Words you kept",
        emptyState: "When you undo a fix, the word you kept appears here and is not changed again.",
        items: s().rejectedWords.map((word) => ({ name: word, id: word, searchable: false })),
        onDelete: (index) => {
          s().rejectedWords.splice(index, 1);
          void this.plugin.saveSettings().then(() => this.update());
        },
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
  }

  private async checkConnection(): Promise<void> {
    await this.plugin.client.reconnect();
    new Notice(this.plugin.describeDaemon());
    this.update();
  }
}
