/**
 * The part of CodeMirror's `Text` that the shared plugin modules use, over a plain string.
 * tsconfig maps their type-only `@codemirror/state` import here.
 */
export class Text {
  static readonly empty = new Text("");

  constructor(private readonly content: string) {}

  get length(): number {
    return this.content.length;
  }

  toString(): string {
    return this.content;
  }

  sliceString(from: number, to = this.content.length): string {
    return this.content.slice(Math.max(0, from), Math.max(0, to));
  }

  lineAt(pos: number): { from: number; to: number; number: number; text: string } {
    const at = Math.min(this.content.length, Math.max(0, pos));
    const from = at === 0 ? 0 : this.content.lastIndexOf("\n", at - 1) + 1;
    const end = this.content.indexOf("\n", at);
    const to = end < 0 ? this.content.length : end;
    let number = 1;
    for (let i = this.content.indexOf("\n"); i >= 0 && i < from; i = this.content.indexOf("\n", i + 1)) number++;
    return { from, to, number, text: this.content.slice(from, to) };
  }

  /** Lines `from` up to but not including `to`, counted from 1. */
  *iterLines(from: number, to: number): Generator<string> {
    let start = 0;
    for (let n = 1; n < to; n++) {
      const end = this.content.indexOf("\n", start);
      if (n >= from) yield this.content.slice(start, end < 0 ? undefined : end);
      if (end < 0) return;
      start = end + 1;
    }
  }
}
