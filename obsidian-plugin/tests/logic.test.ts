import { Text } from "@codemirror/state";
import { describe, expect, it } from "vitest";
import { DEFAULT_SETTINGS, isLoopbackUrl, normalizeSettings, parseWordList } from "../src/config";
import { Memory } from "../src/memory";
import { errorTypeOf, type Decision } from "../src/protocol";
import { editDistance, isLearnable } from "../src/typing";
import { collectVocab, MAX_TERMS } from "../src/vocab";
import { CONTEXT_BEFORE, extractSingle, extractTrailing, type GuardOptions } from "../src/window";

const open: GuardOptions = { protectProperNames: true, fixObviousNameTypos: true, isBlocked: () => false };
const at = (s: string): { doc: Text; cursor: number } => ({
  doc: Text.of(s.replace("|", "").split("\n")),
  cursor: s.indexOf("|"),
});
const trailing = (s: string, count: number, skip: number, options = open, finished = false) => {
  const { doc, cursor } = at(s);
  const batch = extractTrailing(doc, cursor, count, skip, options, finished);
  if (batch) {
    const joined = batch.textBefore + batch.words.map((w) => w.word + w.gap_after).join("") + batch.textAfter;
    // The contract: the pieces always concatenate back to a slice of the document.
    expect(doc.toString()).toContain(joined);
    for (const t of batch.targets) expect(doc.sliceString(t.from, t.to)).toBe(t.text);
  }
  return batch;
};

describe("single-word extraction", () => {
  it("takes the word before the space", () => {
    const { doc, cursor } = at("I saw teh |");
    expect(extractSingle(doc, cursor, open)).toMatchObject({
      target: { from: 6, to: 9, text: "teh", soft: null },
      textBefore: "I saw ",
      textAfter: " ",
    });
  });
  it("waits while the word is unfinished", () => {
    const { doc, cursor } = at("I saw teh|");
    expect(extractSingle(doc, cursor, open)).toBeNull();
  });
  it("does not reach back past a number", () => {
    const { doc, cursor } = at("teh 2026 |");
    expect(extractSingle(doc, cursor, open)).toBeNull();
  });
  it("flags a lone name as soft, or blocks it when configured", () => {
    const { doc, cursor } = at("we met Henrikson |");
    expect(extractSingle(doc, cursor, open)?.target.soft).toBe("proper-name");
    expect(extractSingle(doc, cursor, { ...open, fixObviousNameTypos: false })).toBeNull();
    expect(extractSingle(doc, cursor, { ...open, protectProperNames: false })?.target.soft).toBeNull();
  });
  it("cuts long context on a word boundary, outside inline code", () => {
    const { doc, cursor } = at(`${"alpha ".repeat(50)}\`${"code ".repeat(100)}\` ${"beta ".repeat(20)}teh |`);
    const before = extractSingle(doc, cursor, open)!.textBefore;
    expect(before.length).toBeLessThanOrEqual(CONTEXT_BEFORE);
    expect(before).not.toContain("`");
    expect(before.startsWith("beta")).toBe(true);
  });
});

describe("delayed window extraction", () => {
  it("skips the newest word and stops before the half-typed one", () => {
    const batch = trailing("I wrote a world document abo|", 2, 1);
    // "a" is too short to correct, so it is context rather than a target.
    expect(batch?.words).toEqual([{ id: 0, word: "world", gap_after: "" }]);
    expect(batch?.textAfter).toBe(" document ");
    expect(batch?.textBefore).toBe("I wrote a ");
  });
  it("keeps up to three words in order", () => {
    const batch = trailing("now their going home today |", 3, 1);
    expect(batch?.words.map((w) => w.word)).toEqual(["their", "going", "home"]);
    expect(batch?.textAfter).toBe(" today ");
  });
  it("folds protected words into the gaps", () => {
    const batch = trailing("so form `code` Kaelen Vance form then |", 4, 1);
    expect(batch?.words.map((w) => w.word)).toEqual(["form"]);
    const wide = trailing("ask form 2026 form then |", 3, 1);
    expect(wide?.words).toEqual([
      { id: 0, word: "ask", gap_after: " " },
      { id: 1, word: "form", gap_after: " 2026 " },
      { id: 2, word: "form", gap_after: "" },
    ]);
  });
  it("never crosses a line, and Enter finishes the last word", () => {
    expect(trailing("wrong world\n|", 3, 0)).toBeNull();
    expect(trailing("a wrong world|\n", 2, 0, open, true)?.words.map((w) => w.word)).toEqual(["wrong", "world"]);
  });
  it("returns nothing inside code", () => {
    expect(trailing("```\nfix teh code now |", 3, 1)).toBeNull();
  });
  it("handles emoji without shifting", () => {
    expect(trailing("🎉🎉 a world document |", 1, 1)?.words[0]?.word).toBe("world");
  });
});

describe("learning filter", () => {
  it.each([["teh", "the"], ["becuase", "because"], ["world", "word"], ["wrol", "world"]])("learns %s → %s", (a, b) =>
    expect(isLearnable(a, b)).toBe(true));
  it.each([["teh", "teh"], ["Teh", "teh"], ["wor", "world"], ["cat", "house"], ["good", "great"], ["ab1", "abc"], ["a", "I"]])(
    "ignores %s → %s",
    (a, b) => expect(isLearnable(a, b)).toBe(false),
  );
  it("counts a swap as one edit", () => expect(editDistance("teh", "the")).toBe(1));
});

describe("memory", () => {
  it("protects a rejected non-word everywhere", () => {
    const memory = new Memory();
    expect(memory.reject("Kubectl", "Subject", "non_word")).toBe(true);
    expect(memory.reject("kubectl", "subject", "non_word")).toBe(false);
    expect(memory.blocksWord("kubectl")).toBe(true);
  });
  it("rejecting a real-word fix rules out only that pair", () => {
    const memory = new Memory();
    expect(memory.reject("world", "word", "real_word")).toBe(false);
    expect(memory.blocksWord("world")).toBe(false);
    expect(memory.blocksPair("World", "Word")).toBe(true);
    expect(memory.blocksPair("world", "would")).toBe(false);
  });
  it("forgets a word taken off the list, and only that word", () => {
    const memory = new Memory();
    memory.reject("hsrd", "hard", "non_word");
    memory.reject("itts", "it's", "non_word");
    memory.reject("world", "word", "real_word");
    memory.setRejectedWords(["itts"]);
    expect(memory.blocksPair("hsrd", "hard")).toBe(false);
    expect(memory.blocksPair("itts", "it's")).toBe(true);
    expect(memory.blocksPair("world", "word")).toBe(true);
    memory.setIgnored(["brb"]);
    memory.clear();
    expect(["itts", "world"].some((w) => memory.blocksPair(w, w === "itts" ? "it's" : "word"))).toBe(false);
    expect(memory.blocksWord("brb")).toBe(true);
  });
});

describe("settings", () => {
  it("repairs bad values", () => {
    const s = normalizeSettings({ realWordThreshold: 7, delayedWords: 99, daemonUrl: "https://evil.example", rejectedWords: null });
    expect(s).toMatchObject({ realWordThreshold: 1, delayedWords: 3, daemonUrl: DEFAULT_SETTINGS.daemonUrl, rejectedWords: [] });
    expect(normalizeSettings(null)).toEqual(DEFAULT_SETTINGS);
  });
  it("accepts only this machine", () => {
    expect(["http://127.0.0.1:8765", "http://localhost:9/"].every(isLoopbackUrl)).toBe(true);
    expect(["http://10.0.0.2:8765", "http://127.0.0.1.evil.com", "nope", ""].some(isLoopbackUrl)).toBe(false);
  });
  it("parses word lists", () => expect(parseWordList(" foo, bar\nfoo\n\n")).toEqual(["foo", "bar"]));
});

it("reads the error type from the engine's reasons, defaulting to the strict one", () => {
  const d = (reason: string): Decision => ({ action: "replace", confidence: 1, reason });
  expect(errorTypeOf(d("non_word:symspell"))).toBe("non_word");
  expect(errorTypeOf(d("real_word:confusion"))).toBe("real_word");
  expect(errorTypeOf(d("something new"))).toBe("real_word");
});

describe("vault vocabulary", () => {
  const note = (title: string, extra = {}) => ({ title, aliases: [], tags: [], headings: [], ...extra });
  it("dedupes, cleans tags and skips date-only titles", async () => {
    const vocab = await collectVocab(
      "V",
      [note("Kaelen Vance", { aliases: ["KV"], tags: ["#proj/a", "#proj/a"], headings: ["Intro"] }), note("2026-12-28"), note("Kaelen Vance")],
      ["zork"],
      async () => {},
    );
    expect(vocab).toEqual({ vault: "V", titles: ["Kaelen Vance"], aliases: ["KV"], tags: ["proj/a"], headings: ["Intro"], custom: ["zork"] });
  });
  it("caps the total, cutting headings first, and yields while collecting", async () => {
    let pauses = 0;
    const notes = Array.from({ length: MAX_TERMS }, (_, i) => note(`Note ${i}`, { headings: [`Head ${i}`] }));
    const vocab = await collectVocab("V", notes, ["zork"], async () => void pauses++);
    expect(vocab.custom).toEqual(["zork"]);
    expect(vocab.titles.length).toBe(MAX_TERMS - 1);
    expect(vocab.headings).toEqual([]);
    expect(pauses).toBe(100);
  });
});
