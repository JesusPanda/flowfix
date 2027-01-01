import { PLUGIN_DEFAULTS } from "./shared";

export interface Settings {
  enabled: boolean;
  fixNonWords: boolean;
  fixRealWords: boolean;
  nonWordThreshold: number;
  realWordThreshold: number;
  /** How many words behind the cursor are re-checked once their right context exists. */
  delayedWords: number;
  protectProperNames: boolean;
  /** With protection on, still allow a very confident non-word fix on a lone capitalized word. */
  fixObviousNameTypos: boolean;
  properNameThreshold: number;
  highlightFixes: boolean;
  /** Remember undone fixes and hand-corrected typos. Off, an undone fix only stays undone where it is. */
  learnFromEdits: boolean;
  /** One word per line or comma-separated. */
  ignoreList: string;
  /** Words the user rejected a non-word fix for. */
  rejectedWords: string[];
  /** Install new releases of the extension without asking. */
  autoUpdateUI: boolean;
  /** Install new releases of the active model without asking. */
  autoUpdateModel: boolean;
  /** "all": every site except `pausedSites`. "chosen": only `allowedSites`. */
  siteMode: "all" | "chosen";
  pausedSites: string[];
  allowedSites: string[];
}

export const DEFAULT_SETTINGS: Settings = {
  enabled: true,
  fixNonWords: PLUGIN_DEFAULTS.fixNonWords,
  fixRealWords: PLUGIN_DEFAULTS.fixRealWords,
  nonWordThreshold: PLUGIN_DEFAULTS.nonWordThreshold,
  realWordThreshold: PLUGIN_DEFAULTS.realWordThreshold,
  delayedWords: PLUGIN_DEFAULTS.delayedWords,
  protectProperNames: PLUGIN_DEFAULTS.protectProperNames,
  fixObviousNameTypos: PLUGIN_DEFAULTS.fixObviousNameTypos,
  properNameThreshold: PLUGIN_DEFAULTS.properNameThreshold,
  highlightFixes: PLUGIN_DEFAULTS.highlightFixes,
  learnFromEdits: PLUGIN_DEFAULTS.learnFromEdits,
  ignoreList: "",
  rejectedWords: [],
  autoUpdateUI: PLUGIN_DEFAULTS.autoUpdateUI,
  autoUpdateModel: PLUGIN_DEFAULTS.autoUpdateModel,
  siteMode: "all",
  pausedSites: [],
  allowedSites: [],
};

const LIMITS: Partial<Record<keyof Settings, [number, number]>> = {
  nonWordThreshold: [0, 1],
  realWordThreshold: [0, 1],
  properNameThreshold: [0, 1],
  delayedWords: [0, 3],
};

/** Merge stored data over the defaults, dropping unknown keys and anything of the wrong type or out of range. */
export function normalizeSettings(stored: unknown): Settings {
  const source = (stored ?? {}) as Record<string, unknown>;
  const result: Record<string, unknown> = {};
  for (const [key, fallback] of Object.entries(DEFAULT_SETTINGS)) {
    const value = source[key];
    if (Array.isArray(fallback)) {
      result[key] = Array.isArray(value) ? [...new Set(value.filter((v) => typeof v === "string" && v))] : [];
    } else if (typeof value !== typeof fallback || Number.isNaN(value)) {
      result[key] = fallback;
    } else {
      const limit = LIMITS[key as keyof Settings];
      result[key] = limit ? Math.min(limit[1], Math.max(limit[0], value as number)) : value;
    }
  }
  result.delayedWords = Math.round(result.delayedWords as number);
  if (result.siteMode !== "chosen") result.siteMode = "all";
  return result as unknown as Settings;
}

export function isSiteOn(settings: Settings, host: string): boolean {
  return settings.siteMode === "all" ? !settings.pausedSites.includes(host) : settings.allowedSites.includes(host);
}

/** The settings change that turns FlowFix on or off for one site, whichever list is in use. */
export function siteToggle(settings: Settings, host: string, on: boolean): Partial<Settings> {
  const without = (list: string[]): string[] => list.filter((h) => h !== host);
  return settings.siteMode === "all"
    ? { pausedSites: on ? without(settings.pausedSites) : [...without(settings.pausedSites), host] }
    : { allowedSites: on ? [...without(settings.allowedSites), host] : without(settings.allowedSites) };
}
