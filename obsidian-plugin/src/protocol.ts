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

export interface VaultVocab {
  vault: string;
  titles: string[];
  aliases: string[];
  headings: string[];
  tags: string[];
  custom: string[];
}

export function errorTypeOf(decision: Decision): ErrorType {
  if (decision.error_type === "non_word" || decision.error_type === "real_word") return decision.error_type;
  // Unknown reasons are judged by the stricter real-word threshold.
  return /^non[_-]?word/i.test(decision.reason ?? "") ? "non_word" : "real_word";
}
