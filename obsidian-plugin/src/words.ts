import { inlineProtectedRanges, overlaps, type Range } from "./markdown";

export interface Word extends Range {
  text: string;
}

const WORD = /[\p{L}\p{M}]+(?:['’][\p{L}\p{M}]+)*/gu;
export const isWordChar = (ch: string | undefined): boolean => ch !== undefined && /[\p{L}\p{M}\p{N}'’]/u.test(ch);
export const hasWord = (text: string): boolean => /[\p{L}\p{N}]/u.test(text);

export function wordsIn(line: string): Word[] {
  return Array.from(line.matchAll(WORD), (m) => ({ from: m.index, to: m.index + m[0].length, text: m[0] }));
}

/** The last word that ends at or before `end`, skipping punctuation and spaces but not digits. */
export function lastWordBefore(line: string, end: number): Word | null {
  const m = /([\p{L}\p{M}\p{N}]+(?:['’][\p{L}\p{M}\p{N}]+)*)[^\p{L}\p{M}\p{N}]*$/u.exec(line.slice(0, end));
  if (!m) return null;
  return { from: m.index, to: m.index + m[1]!.length, text: m[1]! };
}

export type Guard =
  | "too-short"
  | "markdown"
  | "number"
  | "identifier"
  | "acronym"
  | "mixed-case"
  | "multi-word-name"
  /** Soft: a lone capitalized word mid-sentence. May still get a very confident non-word fix. */
  | "proper-name";

const SENTENCE_END = /(?:^|[.!?…])["'”’)\]*_~]*\s+$|^$/u;
/** Markdown that can sit between the start of a line and its first word. */
const LINE_LEAD = /^\s*(?:>\s?)*\s*(?:#{1,6}\s+|(?:[-*+]|\d+[.)])\s+(?:\[.\]\s+)?)?(?:\[![\w-]+\][+-]?\s*)?["'“‘(*_~=|\s]*$/u;

/** A full stop here does not end the sentence: "Dr. Smyth", "J. Smyth", "vs. Arsenal". */
const ABBREVIATION = /(?:^|[^\p{L}])(?:Dr|Mr|Mrs|Ms|Mx|Prof|St|Jr|Sr|Rev|Gen|Sen|vs|etc|e\.g|i\.e|cf|\p{Lu})\.\s+$/u;

function startsSentence(line: string, at: number): boolean {
  const before = line.slice(0, at);
  if (LINE_LEAD.test(before)) return true;
  if (ABBREVIATION.test(before)) return false;
  return SENTENCE_END.test(before.replace(/["'“‘(*_~=]+$/u, ""));
}

const isCapitalized = (word: string): boolean => /^\p{Lu}/u.test(word);
/** Capitalized words that say nothing about their neighbours being a name. */
const isPronounI = (word: string): boolean => /^I(?:['’]\p{L}+)?$/u.test(word);

/** Why this word must not be touched, or null if it is fair game. `ranges` are the line's protected spans. */
export function guardWord(line: string, word: Word, ranges: Range[] = inlineProtectedRanges(line)): Guard | null {
  const { from, to, text } = word;
  if (overlaps(ranges, from, to)) return "markdown";

  // The whitespace-delimited token around the word: "v2.1", "$50", "14:30", "src/main.ts", "snake_case".
  const chunkFrom = from - /\S*$/.exec(line.slice(0, from))![0].length;
  const chunkTo = to + /^\S*/.exec(line.slice(to))![0].length;
  const chunk = line.slice(chunkFrom, chunkTo);
  if (/\p{N}/u.test(chunk)) return "number";
  if (/[\\/@=<>{}|]|::|\p{L}[._:#&+]+\p{L}|_\p{L}+_\p{L}|--?\p{L}+=/u.test(chunk) || /^(?:--?|\.)\p{L}/u.test(chunk)) {
    return "identifier";
  }

  if (text.length < 2) return "too-short";
  const letters = text.replace(/['’]\p{L}+$/u, "");
  if (letters.length > 1 && letters === letters.toUpperCase() && letters !== letters.toLowerCase()) return "acronym";
  if (/\p{Lu}/u.test(text.slice(1))) return "mixed-case";

  if (isCapitalized(text) && !isPronounI(text)) {
    const all = wordsIn(line);
    const index = all.findIndex((w) => w.from === from);
    const joined = (a: Word | undefined, b: Word | undefined): boolean =>
      !!a && !!b && (a.text.length === 1 ? /^(?:\. ?|[ \t]+|-)$/ : /^(?:[ \t]+|-)$/).test(line.slice(a.to, b.from));
    const previous = all[index - 1];
    const next = all[index + 1];
    const starts = startsSentence(line, from);
    if (!starts && joined(previous, word) && isCapitalized(previous!.text) && !isPronounI(previous!.text)) {
      return "multi-word-name";
    }
    if (joined(word, next) && isCapitalized(next!.text) && !isPronounI(next!.text)) return "multi-word-name";
    if (!starts) return "proper-name";
  }
  return null;
}
