import { Text } from "@codemirror/state";
import { describe, expect, it } from "vitest";
import { lineContext } from "../src/markdown";
import { guardWord, wordsIn } from "../src/words";

const doc = (s: string): Text => Text.of(s.split("\n"));

/** Guard verdict for the word marked with «guillemets». */
function verdict(marked: string): string | null {
  const from = marked.indexOf("«");
  const to = marked.indexOf("»") - 1;
  const line = marked.replace(/[«»]/g, "");
  return guardWord(line, { from, to, text: line.slice(from, to) });
}

/** Is the line holding "teh" protected as a block? */
function blockProtected(text: string): boolean {
  const lines = text.split("\n");
  return lineContext(doc(text), lines.findIndex((l) => l.includes("teh")) + 1).protected;
}

describe("prose stays fixable", () => {
  it.each([
    "I saw «teh» cat",
    "«Teh» cat sat",
    "- «Teh» cat sat",
    "- [ ] «Teh» cat",
    "1. «Teh» cat",
    "> «teh» quote",
    "> [!note] «Teh» title",
    "## «Teh» plan",
    "It ended. «Teh» next day",
    "this is **«teh»** point",
    "this is _«teh»_ point",
    "a well-«knwon» fact",
    "I «dont» know",
    "`code` then «teh» rest",
    "[[Link]] then «teh» rest",
    "costs $50 and «teh» other $60",
    "| a | «teh» |",
    "see (and «teh» rest)",
    "one, «teh», two",
    "Then I «thikn» so",
  ])("%s", (line) => expect(verdict(line)).toBeNull());
});

describe("inline Markdown is off limits", () => {
  it.each([
    "run `«teh» cmd` now",
    "run `«teh»",
    "run ``a ` «teh»`` now",
    "so $«teh» = x$ holds",
    "so $x + «teh»",
    "so $$«teh»$$ holds",
    "see [[«Teh» Note]] now",
    "see [[Note|«teh» alias]]",
    "see [[«teh»",
    "see ![[«teh».png]]",
    "a [«teh» link](https://x.y) here",
    "a [link](https://x.y/«teh») here",
    "a [link](«teh»",
    "a [link][«teh»]",
    "note[^«teh»] here",
    "[«teh»]: https://x.y",
    "at https://x.y/«teh» now",
    "at www.«teh».org now",
    "mail «teh»@x.org now",
    "tagged #«teh» here",
    "tagged #project/«teh» here",
    '<span class="«teh»">x</span>',
    '<span class="«teh»',
    "<code>«teh»</code>",
    "<!-- «teh» -->",
    "{{«teh»}}",
    "<% «teh» %>",
    "text ^«teh»",
  ])("%s", (line) => expect(verdict(line)).toBe("markdown"));
});

describe("blocks are off limits", () => {
  it.each([
    ["backtick fence", "a\n```js\nteh\n```"],
    ["unclosed fence", "```\nteh"],
    ["tilde fence", "~~~\nteh\n~~~"],
    ["longer fence holding a shorter one", "````\n```\nteh\n```\n````"],
    ["fence in a callout", "> [!note]\n> ```\n> teh\n> ```"],
    ["fence in a list", "- item\n  ```\n  teh\n  ```"],
    ["frontmatter", "---\ntitle: x\nteh: y\n---\nbody"],
    ["unclosed frontmatter", "---\nteh"],
    ["math block", "$$\nteh\n$$"],
    ["HTML comment", "<!--\nteh\n-->"],
    ["pre block", "<pre>\nteh\n</pre>"],
    ["indented code", "para\n\n    teh"],
    ["fence line itself", "```teh"],
  ])("%s", (_name, text) => expect(blockProtected(text)).toBe(true));

  it.each([
    ["after a fence", "```\nx\n```\nteh"],
    ["after frontmatter", "---\na: b\n---\nteh"],
    ["after a rule mid-note", "a\n\n---\n\nteh"],
    ["after a math block", "$$\nx\n$$\nteh"],
    ["after one-line math", "$$x$$\nteh"],
    ["nested list item", "- a\n    - teh"],
    ["list continuation", "- a\n\n    teh"],
    ["inline triple backticks", "```x``` y\nteh"],
    ["after inline code that mentions $$", "use `$$` here\nteh"],
    ["after an HTML comment", "<!--\nx\n-->\nteh"],
  ])("prose %s", (_name, text) => expect(blockProtected(text)).toBe(false));

  it("starts context after the last protected block", () => {
    const text = "```\ncode\n```\nprose teh";
    expect(lineContext(doc(text), 4).proseStart).toBe(text.indexOf("prose"));
  });
});

describe("numbers, versions and identifiers", () => {
  it.each(["in «v2»", "in «v»2.1", "at 14:30«pm»", "cost $50«k»", "the 3«rd»", "2026-«Dec»-28", "about 3.14«rad»"])(
    "number: %s",
    (line) => expect(verdict(line)).toBe("number"),
  );
  it.each(["the snake_«csae» name", "file «mian».ts", "src/«mian»", "C:\\«tmp»", "with --«flga»", "«key»:: value", "a=«b»c", "example.«cmo»"])(
    "identifier: %s",
    (line) => expect(verdict(line)).toBe("identifier"),
  );
  it.each([
    ["the «NASA» probe", "acronym"],
    ["the «NASA's» probe", "acronym"],
    ["my «iPhone» here", "mixed-case"],
    ["on «GitHub» now", "mixed-case"],
    ["met «O'Brien» there", "mixed-case"],
    ["x «a» y", "too-short"],
  ])("%s", (line, guard) => expect(verdict(line)).toBe(guard));
});

describe("proper names", () => {
  it.each([
    "met «Kaelen» Vance today",
    "met Kaelen «Vance» today",
    "«Kaelen» Vance spoke",
    "Kaelen «Vance» spoke",
    "with J. «Smyth» today",
    "the «Smith»-Jones deal",
  ])("full name: %s", (line) => expect(verdict(line)).toBe("multi-word-name"));

  it.each(["we met «Henriksson» today", "ask Dr. «Smyth» now", "so I «Thikn» it", "and «Tokio» is far", "a game called “«Zork»” once"])(
    "lone name: %s",
    (line) => expect(verdict(line)).toBe("proper-name"),
  );
});

it("finds words with accents and apostrophes", () => {
  expect(wordsIn("don’t café naïve 3rd").map((w) => w.text)).toEqual(["don’t", "café", "naïve", "rd"]);
});

it("scans a 20,000-line note quickly", () => {
  const big = doc(Array.from({ length: 20_000 }, (_, i) => (i % 9 ? "Some ordinary prose with `code` in it." : "- item")).join("\n"));
  lineContext(big, big.lines);
  const start = performance.now();
  for (let i = 0; i < 5; i++) lineContext(big, big.lines);
  const each = (performance.now() - start) / 5;
  console.log(`20,000-line scan: ${each.toFixed(1)} ms`);
  expect(each).toBeLessThan(50);
});
