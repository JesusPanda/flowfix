import type { Settings } from "./config";
import type { BatchRequest, CorrectRequest, Feedback, HealthResponse, ModelTier } from "./shared";

/** `blocked`: the daemon runs but refuses this extension's Origin. */
export type DaemonState = "connecting" | "online" | "loading" | "offline" | "blocked";

/** Content script → background. */
export type PageMessage =
  | { type: "correct"; request: CorrectRequest }
  | { type: "correct-batch"; request: BatchRequest }
  | { type: "feedback"; item: Feedback }
  | { type: "fixed"; count: number }
  /** A fix was undone. `word` is set when the word should be kept from now on. */
  | { type: "rejected"; word: string | null };

/** Popup → background. */
export type PopupMessage =
  | { type: "status"; recheck?: boolean }
  | { type: "update-settings"; patch: Partial<Settings> }
  /** Answered with `ModelsResponse | null`. */
  | { type: "models" }
  /** Answered with `SelectOutcome`. The popup follows a long switch itself, because Chrome may stop the worker. */
  | { type: "select-model"; tier: ModelTier; deleteOthers: boolean };

export interface CorrectionReply {
  reply: unknown;
  /** Above zero while the daemon cannot be used. The page stops asking for this long. */
  retryInMs: number;
}

export interface Status {
  state: DaemonState;
  health: HealthResponse | null;
  latencyMs: number | null;
  fixCount: number;
}
