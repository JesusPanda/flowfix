export interface Change {
  from: number;
  /** End of the replaced part in the old text. */
  to: number;
  text: string;
}

/**
 * The single change that turns `before` into `after`. `cursor` settles where it happened when the text alone
 * cannot: adding an "a" to "aa" could be any of three positions, but the caret is right behind it.
 */
export function diff(before: string, after: string, cursor: number | null): Change | null {
  if (before === after) return null;
  const shorter = Math.min(before.length, after.length);
  let suffix = 0;
  if (cursor !== null && after.length - cursor <= shorter && before.endsWith(after.slice(cursor))) {
    suffix = after.length - cursor;
  } else {
    while (suffix < shorter && before[before.length - 1 - suffix] === after[after.length - 1 - suffix]) suffix++;
  }
  let prefix = 0;
  while (prefix < shorter - suffix && before[prefix] === after[prefix]) prefix++;
  return { from: prefix, to: before.length - suffix, text: after.slice(prefix, after.length - suffix) };
}

/** Follows a position through a change. At an insertion, a negative `side` stays before it. Same rules as CodeMirror. */
export function mapPos(pos: number, change: Change, side: -1 | 1): number {
  const { from, to, text } = change;
  if (pos < from) return pos;
  if (pos > to || (pos === to && to > from)) return pos + text.length - (to - from);
  if (pos === from && to > from) return from;
  return side < 0 ? from : from + text.length;
}
