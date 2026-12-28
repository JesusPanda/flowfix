import type { Text } from "@codemirror/state";
import { inlineProtectedRanges, lineContext } from "./markdown";
import type { BatchWord } from "./protocol";
import { guardWord, isWordChar, lastWordBefore, wordsIn, type Guard, type Word } from "./words";

export const CONTEXT_BEFORE = 512;
export const CONTEXT_AFTER = 128;

/** A word the daemon may be asked about. Offsets are document offsets. */
export interface Target extends Word {
  /** A soft guard that restricts the word to non-word fixes (and raises the bar for proper names). */
  soft: "proper-name" | "retyped" | null;
}

export interface GuardOptions {
  protectProperNames: boolean;
  fixObviousNameTypos: boolean;
  /** Extra per-word veto: ignore list, rejected fixes, words the user did not just type. */
  isBlocked(word: Word): boolean;
  /** Words the user backspaced and retyped: still fix if misspelled, never swap if it is a valid word. */
  isNonWordOnly?(word: Word): boolean;
}

/** null when the word must not be touched. */
function toTarget(word: Word, guard: Guard | null, lineFrom: number, options: GuardOptions): Target | null {
  const target: Target = { from: lineFrom + word.from, to: lineFrom + word.to, text: word.text, soft: null };
  if (guard === "proper-name" || guard === "multi-word-name") {
    if (options.protectProperNames) {
      if (guard === "multi-word-name" || !options.fixObviousNameTypos) return null;
      target.soft = "proper-name";
    }
  } else if (guard) return null;
  if (options.isBlocked(target)) return null;
  if (!target.soft && options.isNonWordOnly?.(target)) target.soft = "retyped";
  return target;
}

export interface SingleCheck {
  target: Target;
  textBefore: string;
  textAfter: string;
}

/** The word that was just finished before `cursor`. */
export function extractSingle(doc: Text, cursor: number, options: GuardOptions): SingleCheck | null {
  const line = doc.lineAt(cursor);
  const word = lastWordBefore(line.text, cursor - line.from);
  // A word glued to the cursor is still being typed.
  if (!word || word.to === cursor - line.from) return null;
  const context = lineContext(doc, line.number);
  if (context.protected) return null;
  const ranges = inlineProtectedRanges(line.text);
  const target = toTarget(word, guardWord(line.text, word, ranges), line.from, options);
  if (!target) return null;
  return {
    target,
    textBefore: contextBefore(doc, target.from, context.proseStart),
    textAfter: line.text.slice(word.to, word.to + CONTEXT_AFTER),
  };
}

export interface BatchCheck {
  targets: Target[];
  words: BatchWord[];
  textBefore: string;
  textAfter: string;
}

/**
 * The last `count` finished words before `cursor` on its line, skipping the newest `skip` of them.
 * Untouchable words are folded into the gaps so the daemon still sees them as context.
 * A word touching the cursor counts as half-typed unless `lineFinished`, i.e. the user pressed Enter there.
 */
export function extractTrailing(
  doc: Text,
  cursor: number,
  count: number,
  skip: number,
  options: GuardOptions,
  lineFinished = false,
): BatchCheck | null {
  if (count <= 0) return null;
  const line = doc.lineAt(cursor);
  const at = cursor - line.from;
  const partial = !lineFinished && isWordChar(line.text[at - 1]) ? lastWordBefore(line.text, at) : null;
  const finishedEnd = partial ? partial.from : at;
  const finished = wordsIn(line.text).filter((w) => w.to <= finishedEnd);
  const window = finished.slice(Math.max(0, finished.length - skip - count), finished.length - skip);
  if (!window.length) return null;

  const context = lineContext(doc, line.number);
  if (context.protected) return null;
  const ranges = inlineProtectedRanges(line.text);
  const targets = window
    .map((word) => toTarget(word, guardWord(line.text, word, ranges), line.from, options))
    .filter((t): t is Target => t !== null);
  if (!targets.length) return null;

  const words = targets.map((target, id) => {
    const next = targets[id + 1];
    return { id, word: target.text, gap_after: next ? doc.sliceString(target.to, next.from) : "" };
  });
  // Right context stops before a half-typed word. If nothing is half-typed, include the rest of the line.
  const last = targets[targets.length - 1]!;
  const afterEnd = partial ? line.from + partial.from : line.to;
  return {
    targets,
    words,
    textBefore: contextBefore(doc, targets[0]!.from, context.proseStart),
    textAfter: doc.sliceString(last.to, Math.min(afterEnd, last.to + CONTEXT_AFTER)),
  };
}

/** Prose before `pos`, cut on a word boundary and never starting inside a protected span. */
function contextBefore(doc: Text, pos: number, proseStart: number): string {
  let from = Math.max(proseStart, pos - CONTEXT_BEFORE);
  if (from > proseStart) {
    const line = doc.lineAt(from);
    const inside = inlineProtectedRanges(line.text).find((r) => line.from + r.from < from && line.from + r.to > from);
    if (inside) from = Math.min(pos, line.from + inside.to);
    const text = doc.sliceString(from, pos);
    const space = text.search(/\s/);
    return space < 0 ? text : text.slice(space + 1);
  }
  return doc.sliceString(from, pos);
}
