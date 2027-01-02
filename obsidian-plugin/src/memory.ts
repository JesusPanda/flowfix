import type { ErrorType } from "./protocol";

const key = (word: string): string => word.normalize("NFC").replace(/’/g, "'").toLowerCase();

/** What the user has told us, directly or by undoing, not to change. */
export class Memory {
  private ignored = new Set<string>();
  private words = new Set<string>();
  private pairs = new Set<string>();

  setIgnored(words: Iterable<string>): void {
    this.ignored = new Set(Array.from(words, key));
  }

  setRejectedWords(words: Iterable<string>): void {
    const next = new Set(Array.from(words, key));
    // A word taken off the list can be fixed again, including the way it was fixed before.
    for (const pair of this.pairs) {
      const typed = pair.split("\n")[0]!;
      if (this.words.has(typed) && !next.has(typed)) this.pairs.delete(pair);
    }
    this.words = next;
  }

  /** Everything learned from undone fixes. The ignore list is a setting, and stays. */
  clear(): void {
    this.words.clear();
    this.pairs.clear();
  }

  /**
   * A rejected non-word fix means the word is real to this user, so it is protected outright. A rejected
   * real-word fix only rules out that pair: "world" must stay fixable elsewhere. Returns true if the word is new.
   */
  reject(typed: string, suggested: string, type: ErrorType): boolean {
    this.pairs.add(`${key(typed)}\n${key(suggested)}`);
    if (type !== "non_word" || this.words.has(key(typed))) return false;
    this.words.add(key(typed));
    return true;
  }

  blocksWord(word: string): boolean {
    return this.ignored.has(key(word)) || this.words.has(key(word));
  }

  blocksPair(typed: string, suggested: string): boolean {
    return this.blocksWord(typed) || this.pairs.has(`${key(typed)}\n${key(suggested)}`);
  }
}
