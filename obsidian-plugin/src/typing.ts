import type { Text } from "@codemirror/state";
import { lastWordBefore, isWordChar } from "./words";

export type RunCoverage = "full" | "non-word-only" | "none";

/**
 * Remembers the stretch of text the user has just typed without navigating away.
 * Only words that lie fully inside it may be corrected, so older text is never touched.
 */
export class TypingRun {
  from = -1;
  to = -1;
  /** How the run began: forward typing, backspacing into text, or an explicit mid-text/selection edit. */
  private mode: "typing" | "backspace" | "edit" = "typing";
  /** One timestamp per character in the run. NaN where unknown. */
  private times: number[] = [];

  get active(): boolean {
    return this.from >= 0;
  }

  reset(): void {
    this.from = this.to = -1;
    this.mode = "typing";
    this.times = [];
  }

  private start(at: number, mode: "typing" | "backspace" | "edit"): void {
    this.from = this.to = at;
    this.mode = mode;
    this.times = [];
  }

  /** `after` is the rest of the line behind the insertion, `replaced` is true if a selection was overwritten. */
  insert(at: number, text: string, now: number, after: string, replaced: boolean): void {
    if (replaced || !this.active || at !== this.to) {
      this.start(at, replaced || /[\p{L}\p{N}]/u.test(after) ? "edit" : "typing");
    }
    this.to += text.length;
    // Text that arrives in one lump has no per-key timing.
    if (text.length === 1) this.times.push(now);
    else for (let i = 0; i < text.length; i++) this.times.push(NaN);
  }

  delete(from: number, to: number, doc?: Text): void {
    if (this.active && to === this.to && from >= this.from) {
      this.to = from;
      this.times.length = this.to - this.from;
    } else {
      // Backspacing at the end of text (nothing alphanumeric after the caret): if the caret lands
      // inside a word on the line, cover from that word's start in "backspace" mode so a
      // still-misspelled non-word can still be fixed. Mid-text deletions stay in "edit" mode.
      const line = doc && from <= doc.length ? doc.lineAt(from) : null;
      const midText = line ? /[\p{L}\p{N}]/u.test(doc!.sliceString(from, line.to)) : false;
      if (midText) {
        this.start(from, "edit");
      } else {
        let start = from;
        if (line) {
          while (start > line.from && isWordChar(doc!.sliceString(start - 1, start))) start--;
        }
        this.start(start, "backspace");
        this.to = from;
        this.times = new Array<number>(from - start).fill(NaN);
      }
    }
  }

  /** Follow one of our own replacements. */
  replaceOwn(from: number, to: number, length: number): void {
    if (!this.active) return;
    if (to <= this.from) {
      this.from += length - (to - from);
      this.to += length - (to - from);
    } else if (from >= this.from && to <= this.to) {
      this.times.splice(from - this.from, to - from, ...new Array<number>(length).fill(NaN));
      this.to += length - (to - from);
    } else if (from < this.to) {
      this.reset();
    }
  }

  /** True only when `[from, to]` was typed in the current forward typing run (not pre-existing text). */
  wasTyped(from: number, to: number): boolean {
    return this.active && this.mode === "typing" && from >= this.from && to <= this.to;
  }

  coverage(from: number, to: number, doc: Text): RunCoverage {
    if (!this.active || from < this.from || to > this.to) return "none";
    if (this.mode === "typing" || /[\p{L}\p{N}]/u.test(doc.sliceString(this.from, from))) return "full";
    return this.mode === "backspace" ? "non-word-only" : "none";
  }

  covers(from: number, to: number, doc: Text): boolean {
    return this.coverage(from, to, doc) !== "none";
  }

  /** Gaps before each character, or undefined if any is unknown. */
  keystrokes(from: number, to: number): number[] | undefined {
    const start = from - this.from;
    if (start < 1 || to > this.to) return undefined;
    const gaps: number[] = [];
    for (let i = start; i < to - this.from; i++) {
      const gap = this.times[i]! - this.times[i - 1]!;
      if (!Number.isFinite(gap)) return undefined;
      gaps.push(Math.round(gap));
    }
    return gaps;
  }
}

export interface LearnedPair {
  before: string;
  after: string;
  complete: boolean;
  /** Where the retyped word now sits. */
  from: number;
  to: number;
}

/** Watches for "typed X, backspaced, typed Y". */
export class BackspaceLearner {
  private pending: { word: string; from: number; complete: boolean } | null = null;

  cancel(): void {
    this.pending = null;
  }

  /** `doc` is the document before the deletion. */
  onDelete(doc: Text, from: number, to: number, typedByUser: (from: number, to: number) => boolean): void {
    if (this.pending) {
      // Deleted past the start of the word: this is a rewrite, not a typo repair.
      if (from < this.pending.from) this.pending = null;
      return;
    }
    const line = doc.lineAt(to);
    if (from < line.from) return;
    const word = lastWordBefore(line.text, to - line.from);
    if (!word) return;
    const start = line.from + word.from;
    if (from < start || !typedByUser(start, line.from + word.to)) return;
    this.pending = { word: word.text, from: start, complete: line.from + word.to < to };
  }

  /** Call after an insertion that ends a word. `doc` already contains it; `boundary` is where it was inserted. */
  onBoundary(doc: Text, boundary: number): LearnedPair | null {
    const pending = this.pending;
    this.pending = null;
    if (!pending || boundary <= pending.from) return null;
    const after = doc.sliceString(pending.from, boundary);
    // Several words, or text glued to something else, is not a one-word repair.
    if (!/^[\p{L}\p{M}'’]+$/u.test(after) || isWordChar(doc.sliceString(pending.from - 1, pending.from))) return null;
    return { before: pending.word, after, complete: pending.complete, from: pending.from, to: boundary };
  }
}

/** Is X → Y plausibly a typo repair, rather than a change of mind? */
export function isLearnable(before: string, after: string): boolean {
  const x = before.toLowerCase();
  const y = after.toLowerCase();
  if (x === y || x.length < 2 || y.length < 2 || y.startsWith(x)) return false;
  if (!/^[\p{L}\p{M}'’]+$/u.test(x + y)) return false;
  return editDistance(x, y) <= (Math.max(x.length, y.length) <= 4 ? 1 : 2);
}

/** Optimal string alignment: insert, delete, substitute, or swap two neighbours. */
export function editDistance(a: string, b: string): number {
  const rows = Array.from({ length: a.length + 1 }, (_, i) => [i, ...new Array<number>(b.length).fill(0)]);
  for (let j = 0; j <= b.length; j++) rows[0]![j] = j;
  for (let i = 1; i <= a.length; i++) {
    for (let j = 1; j <= b.length; j++) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      let best = Math.min(rows[i - 1]![j]! + 1, rows[i]![j - 1]! + 1, rows[i - 1]![j - 1]! + cost);
      if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) best = Math.min(best, rows[i - 2]![j - 2]! + 1);
      rows[i]![j] = best;
    }
  }
  return rows[a.length]![b.length]!;
}
