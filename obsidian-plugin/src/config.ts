import { readAttempts, type Attempts } from "./updates";

export interface FlowFixSettings {
  enabled: boolean;
  daemonUrl: string;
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
  syncVault: boolean;
  /** Remember undone fixes and hand-corrected typos. Off, an undone fix only stays undone where it is. */
  learnFromEdits: boolean;
  /** One word per line or comma-separated. */
  ignoreList: string;
  /** Words the user rejected a non-word fix for. */
  rejectedWords: string[];
  /** Install new releases of the plugin without asking. */
  autoUpdateUI: boolean;
  /** Install new releases of the active model without asking. Off, because they are large. */
  autoUpdateModel: boolean;
  updateAttempts: Attempts;
}

export const DEFAULT_SETTINGS: FlowFixSettings = {
  enabled: true,
  daemonUrl: "http://127.0.0.1:8765",
  fixNonWords: true,
  fixRealWords: true,
  nonWordThreshold: 0.6,
  realWordThreshold: 0.9,
  delayedWords: 2,
  protectProperNames: true,
  fixObviousNameTypos: true,
  properNameThreshold: 0.97,
  highlightFixes: true,
  syncVault: true,
  learnFromEdits: true,
  ignoreList: "",
  rejectedWords: [],
  autoUpdateUI: true,
  autoUpdateModel: false,
  updateAttempts: {},
};

const clamp = (value: unknown, low: number, high: number, fallback: number): number =>
  typeof value === "number" && Number.isFinite(value) ? Math.min(high, Math.max(low, value)) : fallback;

/** Merge stored data over the defaults, repairing anything out of range. */
export function normalizeSettings(stored: unknown): FlowFixSettings {
  const s: FlowFixSettings = { ...DEFAULT_SETTINGS, ...((stored as Partial<FlowFixSettings> | null) ?? {}) };
  s.nonWordThreshold = clamp(s.nonWordThreshold, 0, 1, DEFAULT_SETTINGS.nonWordThreshold);
  s.realWordThreshold = clamp(s.realWordThreshold, 0, 1, DEFAULT_SETTINGS.realWordThreshold);
  s.properNameThreshold = clamp(s.properNameThreshold, 0, 1, DEFAULT_SETTINGS.properNameThreshold);
  s.delayedWords = Math.round(clamp(s.delayedWords, 0, 3, DEFAULT_SETTINGS.delayedWords));
  if (!isLoopbackUrl(s.daemonUrl)) s.daemonUrl = DEFAULT_SETTINGS.daemonUrl;
  s.daemonUrl = s.daemonUrl.replace(/\/+$/, "");
  if (!Array.isArray(s.rejectedWords)) s.rejectedWords = [];
  if (typeof s.autoUpdateUI !== "boolean") s.autoUpdateUI = DEFAULT_SETTINGS.autoUpdateUI;
  if (typeof s.autoUpdateModel !== "boolean") s.autoUpdateModel = DEFAULT_SETTINGS.autoUpdateModel;
  s.updateAttempts = readAttempts(s.updateAttempts);
  return s;
}

/** Everything the user types goes to this address, so only this machine is accepted. */
export function isLoopbackUrl(value: unknown): boolean {
  if (typeof value !== "string") return false;
  try {
    const url = new URL(value);
    return url.protocol === "http:" && ["127.0.0.1", "localhost", "[::1]"].includes(url.hostname);
  } catch {
    return false;
  }
}

export function parseWordList(text: string): string[] {
  return [...new Set(text.split(/[\n,]/).map((w) => w.trim()).filter(Boolean))];
}
