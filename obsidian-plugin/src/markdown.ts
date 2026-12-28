import type { Text } from "@codemirror/state";

export interface Range {
  from: number;
  to: number;
}

export interface LineContext {
  /** The whole line is off limits: code, math block, frontmatter or raw HTML. */
  protected: boolean;
  /** Start of the prose that leads up to this line, just after the last protected block. */
  proseStart: number;
}

/** Quote and callout markers can precede any block construct. */
const QUOTE_PREFIX = /^(?:\s{0,3}>\s?)+/;
const LIST_ITEM = /^\s*(?:[-*+]|\d+[.)])\s/;
const LIST_PREFIX = /^\s*(?:(?:[-*+]|\d+[.)])\s+)+/;
const FENCE = /^\s*(`{3,}|~{3,})(.*)$/;
const RAW_HTML_OPEN = /<(pre|code|script|style)\b[^>]*>/i;

/**
 * Work out whether a line sits inside a protected block by walking the document from the top.
 * Deliberately independent of the editor's syntax tree, which may lag behind in long notes.
 */
export function lineContext(doc: Text, lineNumber: number): LineContext {
  let proseStart = 0;
  let offset = 0;
  let n = 0;
  let fence: { char: string; size: number } | null = null;
  let math = false;
  let comment = false;
  let frontmatter = false;
  let rawHtml: string | null = null;
  let inList = false;
  let previousBlank = true;
  let indentedCode = false;

  for (const raw of doc.iterLines(1, lineNumber + 1)) {
    n++;
    const isTarget = n === lineNumber;
    const nextOffset = offset + raw.length + 1;
    let blocked = false;

    if (frontmatter) {
      blocked = true;
      if (/^(?:---|\.\.\.)\s*$/.test(raw)) frontmatter = false;
    } else if (n === 1 && /^---\s*$/.test(raw)) {
      blocked = frontmatter = true;
    } else {
      const line = raw.replace(QUOTE_PREFIX, "");
      const body = line.replace(LIST_PREFIX, "");
      if (fence) {
        blocked = true;
        const close = FENCE.exec(line);
        if (close && close[1]![0] === fence.char && close[1]!.length >= fence.size && !close[2]!.trim()) fence = null;
      } else if (math) {
        blocked = true;
        if (line.includes("$$")) math = false;
      } else if (comment) {
        blocked = true;
        if (line.includes("-->")) comment = false;
      } else if (rawHtml) {
        blocked = true;
        if (line.toLowerCase().includes(`</${rawHtml}`)) rawHtml = null;
      } else {
        const open = FENCE.exec(body);
        const blank = !line.trim();
        const indented = /^(?: {4}|\t)/.test(line);
        if (open && !(open[1]![0] === "`" && open[2]!.includes("`"))) {
          blocked = true;
          fence = { char: open[1]![0]!, size: open[1]!.length };
        } else if (indented && !blank && !inList && (previousBlank || indentedCode)) {
          blocked = indentedCode = true;
        } else {
          if (!blank) {
            indentedCode = false;
            if (LIST_ITEM.test(line)) inList = true;
            else if (!/^\s/.test(line)) inList = false;
          }
          // An odd number of $$ outside inline code opens a block that continues on the next line.
          if (line.includes("$$") && (stripInlineCode(line).match(/\$\$/g)?.length ?? 0) % 2 === 1) {
            math = true;
            blocked = true;
          }
          const commentAt = line.lastIndexOf("<!--");
          if (commentAt >= 0 && line.indexOf("-->", commentAt) < 0) comment = true;
          const html = line.includes("<") ? RAW_HTML_OPEN.exec(stripInlineCode(line)) : null;
          if (html && !line.toLowerCase().includes(`</${html[1]!.toLowerCase()}`)) rawHtml = html[1]!.toLowerCase();
        }
        previousBlank = blank;
      }
    }

    if (isTarget) return { protected: blocked, proseStart: Math.min(proseStart, offset) };
    if (blocked) proseStart = nextOffset;
    offset = nextOffset;
  }
  return { protected: false, proseStart };
}

function stripInlineCode(line: string): string {
  return line.replace(/(`+)(?!`).*?[^`]\1(?!`)/g, (m) => " ".repeat(m.length));
}

/**
 * Protected spans inside one line. Unclosed openers protect the rest of the line, because while the
 * user is typing `code` or [[a link the closing half does not exist yet.
 */
export function inlineProtectedRanges(line: string): Range[] {
  const ranges: Range[] = [];
  const end = line.length;
  let i = 0;
  const add = (to: number): void => {
    ranges.push({ from: i, to: Math.min(to, end) });
    i = Math.max(i + 1, Math.min(to, end));
  };
  const closing = (needle: string, from: number): number => {
    const at = line.indexOf(needle, from);
    return at < 0 ? end : at + needle.length;
  };

  while (i < end) {
    const ch = line[i]!;
    const rest = line.slice(i, i + 9);
    const before = i > 0 ? line[i - 1]! : " ";

    if (ch === "\\") {
      i += 2;
    } else if (ch === "`") {
      const run = /^`+/.exec(line.slice(i))![0].length;
      let close = i + run;
      for (;;) {
        close = line.indexOf("`", close);
        if (close < 0) break;
        const size = /^`+/.exec(line.slice(close))![0].length;
        if (size === run) break;
        close += size;
      }
      add(close < 0 ? end : close + run);
    } else if (rest.startsWith("$$")) {
      add(closing("$$", i + 2));
    } else if (ch === "$") {
      const to = inlineMathEnd(line, i);
      if (to) add(to);
      else i++;
    } else if (rest.startsWith("[[") || rest.startsWith("![[")) {
      add(closing("]]", i + 2));
    } else if (rest.startsWith("{{")) {
      add(closing("}}", i + 2));
    } else if (rest.startsWith("<%")) {
      add(closing("%>", i + 2));
    } else if (rest.startsWith("<!--")) {
      add(closing("-->", i + 4));
    } else if (ch === "[") {
      add(linkEnd(line, i));
    } else if (ch === "<" && /^<[/a-z!]/i.test(rest)) {
      const raw = /^<(pre|code|script|style)\b/i.exec(rest);
      const tagEnd = closing(">", i);
      if (!raw) add(tagEnd);
      else {
        const close = line.toLowerCase().indexOf(`</${raw[1]!.toLowerCase()}`, tagEnd);
        add(close < 0 ? end : closing(">", close));
      }
    } else if (ch === "#" && /[\s([{"'>]/.test(before)) {
      const tag = /^#[\p{L}\p{N}_/-]+/u.exec(line.slice(i));
      if (tag) add(i + tag[0].length);
      else i++;
    } else if (ch === "^" && before === " ") {
      add(i + /^\^[\w-]*/.exec(line.slice(i))![0].length);
    } else {
      i++;
    }
  }

  // Bare URLs and e-mail addresses.
  for (const m of line.matchAll(/\b(?:[a-z][a-z0-9+.-]*:\/\/|www\.|mailto:)\S+|[\w.+-]+@[\w-]+(?:\.[\w-]+)*/gi)) {
    ranges.push({ from: m.index, to: m.index + m[0].length });
  }
  return ranges;
}

/** `$x$` is math but "$50 and $60" is money: the opener needs a non-space after it, the closer one before. */
function inlineMathEnd(line: string, open: number): number | null {
  const next = line[open + 1];
  if (next === undefined || /\s/.test(next)) return null;
  for (let i = open + 1; i < line.length; i++) {
    if (line[i] === "\\") i++;
    else if (line[i] === "$" && i > open + 1 && !/\s/.test(line[i - 1]!) && !/\d/.test(line[i + 1] ?? "")) return i + 1;
  }
  return /\d/.test(next) ? null : line.length;
}

/** End of `[text](url)`, `[text][ref]`, `[^note]`, `[ref]: url` or a plain `[bracket]`. */
function linkEnd(line: string, open: number): number {
  let depth = 0;
  let i = open;
  for (; i < line.length; i++) {
    if (line[i] === "\\") i++;
    else if (line[i] === "[") depth++;
    else if (line[i] === "]" && --depth === 0) break;
  }
  if (i >= line.length) return line.length;
  const next = line[i + 1];
  if (next === ":" && !line.slice(0, open).trim()) return line.length;
  if (next === "[") {
    const at = line.indexOf("]", i + 2);
    return at < 0 ? line.length : at + 1;
  }
  if (next === "(") {
    let parens = 0;
    for (let j = i + 1; j < line.length; j++) {
      if (line[j] === "(") parens++;
      else if (line[j] === ")" && --parens === 0) return j + 1;
    }
    return line.length;
  }
  return i + 1;
}

export const overlaps = (ranges: Range[], from: number, to: number): boolean =>
  ranges.some((r) => r.from < to && r.to > from);
