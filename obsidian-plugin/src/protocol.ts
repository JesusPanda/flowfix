/** Wire types for docs/protocol.md. Keep the two in step. */

export type CheckMode = "space" | "delayed" | "paragraph";
export type ErrorType = "non_word" | "real_word";

export interface HealthResponse {
  status: string;
  model: string;
  device: string;
  vram_mb: number | null;
  ready: boolean;
  version: string;
  protocol?: number;
  instance_id?: string;
  /** Missing in daemons that cannot take back what they learned. */
  can_forget?: boolean;
}

export interface CorrectRequest {
  doc_version: number;
  text_before: string;
  target_word: string;
  text_after: string;
  cursor_offset: number;
  mode: CheckMode;
  vault_terms?: string[];
  keystroke_ms?: number[];
}

export interface Decision {
  action: "keep" | "replace";
  replacement?: string;
  confidence: number;
  reason: string;
  error_type?: ErrorType;
  candidates?: { word: string; score: number }[];
}

export interface CorrectResponse extends Decision {
  doc_version: number;
  latency_ms: number;
}

export interface BatchWord {
  id: number;
  word: string;
  gap_after: string;
}

export interface BatchRequest {
  doc_version: number;
  mode: "delayed" | "paragraph";
  text_before: string;
  words: BatchWord[];
  text_after: string;
  cursor_offset: number;
  vault_terms?: string[];
}

export interface BatchResponse {
  doc_version: number;
  latency_ms: number;
  results: (Decision & { id: number })[];
}

export interface Rejection {
  typed: string;
  suggested: string;
  accepted: false;
  error_type?: ErrorType;
}

export interface SelfCorrection {
  typed_before_backspace: string;
  typed_after_backspace: string;
  typed_before_complete: boolean;
}

export type Feedback = Rejection | SelfCorrection;

/** Sent like feedback, so that it takes its turn after the rejections it takes back. */
export interface Forget {
  forget: "all" | string[];
}

/** `later`: the daemon is unreachable and the request waits. `unsupported`: the daemon is too old. */
export type ForgetOutcome = "done" | "later" | "unsupported";

export function forgetProblem(outcome: ForgetOutcome): string | null {
  if (outcome === "done") return null;
  return outcome === "later"
    ? "The daemon is not running. It will forget once it is back, unless you quit first."
    : "Cleared here, but the daemon is an older version and still remembers. Update the daemon and try again.";
}

export interface VaultVocab {
  vault: string;
  titles: string[];
  aliases: string[];
  headings: string[];
  tags: string[];
  custom: string[];
}

export type ModelTier = "small" | "medium" | "large";
export type ModelStatus = "ok" | "downloading" | "loading" | "cleaning" | "error";

export interface TierInfo {
  id: ModelTier;
  label: string;
  params_m: number;
  disk_mb: number;
  vram_mb: number;
  installed: boolean;
  active: boolean;
  description: string;
}

export interface ModelsResponse {
  active_tier: ModelTier;
  status: ModelStatus;
  /** What the daemon is doing, or what went wrong. */
  progress: string;
  tiers: TierInfo[];
  /** Space freed by the last switch, if the daemon reports it here. */
  freed_mb?: number;
}

export interface SelectModelRequest {
  tier: ModelTier;
  delete_others: boolean;
}

/** With 202 the switch is still running, and only `active_tier`, `status` and `progress` are filled in. */
export interface SelectModelResponse {
  ok: boolean;
  active_tier: ModelTier;
  status: ModelStatus;
  progress?: string;
  deleted_tiers?: ModelTier[];
  freed_mb?: number;
  model?: string;
  vram_mb?: number | null;
}

export interface UpdateInfo {
  channel: "ui" | "models";
  current_version: string;
  latest_version: string;
  latest_tag: string;
  update_available: boolean;
  published_at: string | null;
  release_notes: string;
  /** Added by the Chrome extension's worker for its popup: why its own last try to install this failed. */
  install_error?: string;
}

export interface UpdatesResponse {
  checked_at: string;
  /** GitHub could not be reached. `update_available` is then false on both channels. */
  error?: string;
  ui: UpdateInfo;
  models: UpdateInfo & { active_tier: ModelTier };
  /** The daemon's own code, which it updates by itself. Missing before 0.1.6, which could not. */
  daemon?: {
    current_version: string;
    latest_version: string;
    update_available: boolean;
    /** What keeps it from updating, or what it is doing. */
    note?: string;
  };
}

export type InstallTarget = "ui_obsidian" | "ui_chrome" | "model";
export const PLUGIN_FILES = ["main.js", "styles.css", "manifest.json"] as const;

/** For `model`, the daemon answers as it does for `POST /models/select`. */
export interface InstallReply {
  ok: boolean;
  target: InstallTarget;
  tag: string;
  version: string;
  /** Only for `ui_chrome`: where the new files went. */
  dist_dir?: string;
  /** Only for `ui_obsidian`. */
  files?: Partial<Record<(typeof PLUGIN_FILES)[number], string>>;
  reload_required?: boolean;
}

export function errorTypeOf(decision: Decision): ErrorType {
  if (decision.error_type === "non_word" || decision.error_type === "real_word") return decision.error_type;
  // Unknown reasons are judged by the stricter real-word threshold.
  return /^non[_-]?word/i.test(decision.reason ?? "") ? "non_word" : "real_word";
}
