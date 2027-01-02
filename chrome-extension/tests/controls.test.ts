import { describe, expect, it } from "vitest";
import { backspace, caretOf, decide, mount, tick, type, typeKey } from "./setup";

const AREA = '<textarea id="f"></textarea>';
const value = (el: HTMLElement): string => (el as HTMLTextAreaElement).value;

describe.each([
  ["textarea", AREA],
  ["text input", '<input id="f">'],
  ["search input", '<input id="f" type="search">'],
])("%s", (_name, html) => {
  it("fixes a word at the space and keeps the caret behind it", async () => {
    const { el, daemon } = mount(html);
    await type("I saw teh ");
    await tick(10);
    expect(value(el)).toBe("I saw the ");
    expect(caretOf(el)).toBe(10);
    await type("cat");
    expect(value(el)).toBe("I saw the cat");
    expect(daemon.requests.at(-1)).toMatchObject({ target_word: "teh", text_before: "I saw ", text_after: " ", mode: "space" });
  });

  it("moves the caret along when the replacement has another length", async () => {
    const { el, daemon } = mount(html);
    daemon.single.alot = decide("a lot");
    await type("alot ");
    await tick(10);
    expect(value(el)).toBe("a lot ");
    expect(caretOf(el)).toBe(6);
  });
});

describe("typing", () => {
  it("fixes in the middle of existing text and leaves the caret there", async () => {
    const { el } = mount('<textarea id="f">start end</textarea>');
    (el as HTMLTextAreaElement).setSelectionRange(6, 6);
    document.dispatchEvent(new Event("selectionchange"));
    await type("so teh ");
    await tick(10);
    expect(value(el)).toBe("start so the end");
    expect(caretOf(el)).toBe(13);
  });

  it("fixes at punctuation, but waits after a full stop", async () => {
    const { el, daemon } = mount(AREA);
    await type("teh, teh.");
    await tick(10);
    expect(value(el)).toBe("the, teh.");
    expect(daemon.requests).toHaveLength(1);
    await type(" ");
    await tick(10);
    expect(value(el)).toBe("the, the. ");
  });

  it("sends key timings with a known word", async () => {
    const { daemon } = mount(AREA);
    await type("a teh ");
    await tick(10);
    expect(daemon.requests.at(-1)!.keystroke_ms).toEqual([30, 30, 30]);
  });

  it("does not touch text that was there before", async () => {
    const { el, daemon } = mount('<textarea id="f">teh</textarea>');
    (el as HTMLTextAreaElement).setSelectionRange(3, 3);
    document.dispatchEvent(new Event("selectionchange"));
    await type(" ");
    await tick(500);
    expect(value(el)).toBe("teh ");
    expect(daemon.requests).toHaveLength(0);
  });

  it("does not touch text set by the page", async () => {
    const { el, daemon } = mount(AREA);
    await type("a");
    (el as HTMLTextAreaElement).value = "teh ";
    el.dispatchEvent(new InputEvent("input", { bubbles: true }));
    await tick(500);
    expect(value(el)).toBe("teh ");
    expect(daemon.requests).toHaveLength(0);
  });

  it("does not exceed maxlength", async () => {
    const { el, daemon } = mount('<textarea id="f" maxlength="5"></textarea>');
    daemon.single.alot = decide("a lot");
    await type("alot ");
    await tick(10);
    expect(value(el)).toBe("alot ");
    expect(caretOf(el)).toBe(5);
  });

  it("stays quiet while an input method is composing", async () => {
    const { el, daemon } = mount(AREA);
    el.dispatchEvent(new CompositionEvent("compositionstart", { bubbles: true }));
    await type("teh ");
    await tick(500);
    expect(value(el)).toBe("teh ");
    expect(daemon.requests).toHaveLength(0);
  });

  it("checks the finished line at Enter", async () => {
    const { el, daemon } = mount(AREA);
    daemon.batch.teh = decide("the");
    await type("see teh\n");
    await tick(10);
    expect(value(el)).toBe("see the\n");
    expect(caretOf(el)).toBe(8);
    expect(daemon.batches[0]).toMatchObject({ mode: "paragraph" });
  });
});

describe("thresholds and toggles", () => {
  it.each([
    ["below the misspelling threshold", decide("the", { confidence: 0.59 }), {}, "teh "],
    ["at the misspelling threshold", decide("the", { confidence: 0.6 }), {}, "the "],
    ["below the real-word threshold", decide("the", { confidence: 0.89, error_type: "real_word" }), {}, "teh "],
    ["misspellings off", decide("the"), { fixNonWords: false }, "teh "],
    ["real words off", decide("the", { error_type: "real_word" }), { fixRealWords: false }, "teh "],
    ["a rewrite", decide("something"), {}, "teh "],
    ["markup in the reply", decide("<b>"), {}, "teh "],
  ])("%s", async (_name, decision, settings, expected) => {
    const { el, daemon } = mount(AREA, settings);
    daemon.single.teh = decision;
    await type("teh ");
    await tick(500);
    expect(value(el)).toBe(expected);
  });
});

describe("stale replies", () => {
  it("drops a reply once anything else was typed", async () => {
    const { el, daemon } = mount(AREA);
    daemon.delay = 50;
    await type("teh ");
    typeKey("c");
    await tick(60);
    expect(value(el)).toBe("teh c");
  });

  it("drops a reply that echoes another doc_version", async () => {
    const { el, daemon } = mount(AREA);
    daemon.versionSkew = 1;
    daemon.batch.teh = decide("the");
    await type("teh ");
    await tick(1000);
    expect(value(el)).toBe("teh ");
  });

  it("drops a reply after the page changed the text without any event", async () => {
    const { el, daemon } = mount(AREA);
    daemon.delay = 50;
    await type("teh ");
    (el as HTMLTextAreaElement).value = "teh teh ";
    await tick(100);
    expect(value(el)).toBe("teh teh ");
  });

  it("drops a reply after focus moved elsewhere", async () => {
    const { el, daemon } = mount(`${AREA}<input id="g">`);
    daemon.delay = 50;
    await type("teh ");
    document.getElementById("g")!.focus();
    await tick(100);
    expect(value(el)).toBe("teh ");
  });

  it("asks again about a missed word after a pause", async () => {
    const { el, daemon } = mount(AREA);
    daemon.delay = 50;
    daemon.batch.teh = decide("the");
    await type("teh ca");
    expect(value(el)).toBe("teh ca");
    await tick(500);
    expect(value(el)).toBe("the ca");
    expect(caretOf(el)).toBe(6);
    // The half-typed word is not part of the context.
    expect(daemon.batches.at(-1)).toMatchObject({ words: [{ id: 0, word: "teh" }], text_after: " " });
  });
});

describe("delayed window", () => {
  const real = (word: string) => decide(word, { error_type: "real_word", reason: "real_word:test" });

  it("fixes a real word once the next words exist", async () => {
    const { el, daemon } = mount(AREA);
    await type("I wrote a world ");
    await tick(10);
    expect(value(el)).toBe("I wrote a world ");
    daemon.batch.world = real("word");
    await type("document ");
    await tick(10);
    expect(value(el)).toBe("I wrote a word document ");
    expect(caretOf(el)).toBe(24);
    expect(daemon.batches.at(-1)).toMatchObject({ mode: "delayed", words: expect.arrayContaining([expect.objectContaining({ word: "world" })]) });
  });

  it("asks about the configured number of words, without the newest one", async () => {
    const { daemon } = mount(AREA, { delayedWords: 3 });
    await type("one two three four five ");
    await tick(10);
    expect(daemon.batches.at(-1)!.words.map((w) => w.word)).toEqual(["two", "three", "four"]);
    const { text_before, words, text_after } = daemon.batches.at(-1)!;
    expect(text_before + words.map((w) => w.word + w.gap_after).join("") + text_after).toBe("one two three four five ");
  });

  it("applies several fixes from one reply", async () => {
    const { el, daemon, fixed } = mount(AREA);
    daemon.batch = { know: real("now"), world: real("word") };
    await type("know a world here ");
    await tick(10);
    expect(value(el)).toBe("now a word here ");
    expect(caretOf(el)).toBe(16);
    expect(fixed.map((f) => value(el).slice(f.from, f.to))).toEqual(expect.arrayContaining(["now", "word"]));
  });
});

describe("Backspace", () => {
  it("takes a fix back, reports it and never offers it again", async () => {
    const { el, daemon, rejected } = mount(AREA);
    await type("so teh ");
    await tick(200);
    expect(value(el)).toBe("so the ");
    expect(backspace()).toBe(false);
    await tick(10);
    expect(value(el)).toBe("so teh ");
    expect(caretOf(el)).toBe(7);
    expect(daemon.sent).toEqual([{ typed: "teh", suggested: "the", accepted: false, error_type: "non_word" }]);
    expect(rejected).toEqual([{ typed: "teh", newWord: true }]);
    await type("teh ");
    await tick(500);
    expect(value(el)).toBe("so teh teh ");
  });

  it("deletes as usual within 100 ms, after 8 s and in the middle of a word", async () => {
    const { el } = mount(AREA);
    await type("teh ");
    expect(value(el)).toBe("the ");
    await tick(20);
    expect(backspace()).toBe(true);
    expect(value(el)).toBe("the");

    await type(" teh ");
    await tick(8100);
    expect(backspace()).toBe(true);
    expect(value(el)).toBe("the the");

    await type(" teh ");
    await tick(200);
    await type("c");
    await tick(200);
    expect(backspace()).toBe(true);
    expect(value(el)).toBe("the the the ");
  });

  it("leaves a late fix to an earlier word alone", async () => {
    const { el, daemon, rejected } = mount(AREA);
    daemon.batch.world = decide("word", { error_type: "real_word" });
    await type("a world document ");
    await tick(200);
    expect(value(el)).toBe("a word document ");
    for (let i = 0; i < 4; i++) {
      expect(backspace()).toBe(true);
      await tick(30);
    }
    expect(value(el)).toBe("a word docum");
    expect(rejected).toEqual([]);
    expect(daemon.sent).toEqual([]);
  });

  it("keeps a rejected real word fixable elsewhere", async () => {
    const { daemon, rejected, memory } = mount(AREA);
    daemon.single.world = decide("word", { error_type: "real_word" });
    await type("a world ");
    await tick(200);
    backspace();
    await tick(10);
    expect(rejected).toEqual([{ typed: "world", newWord: false }]);
    expect(memory.blocksPair("world", "word")).toBe(true);
    expect(memory.blocksWord("world")).toBe(false);
    expect(daemon.sent).toEqual([{ typed: "world", suggested: "word", accepted: false, error_type: "real_word" }]);
  });
});

describe("with learning switched off", () => {
  it("still takes a fix back, but remembers and reports nothing", async () => {
    const { el, daemon, rejected, memory } = mount(AREA, { learnFromEdits: false });
    await type("so teh ");
    await tick(200);
    backspace();
    await tick(10);
    expect(value(el)).toBe("so teh ");
    await type("cat ");
    await tick(500);
    expect(value(el)).toBe("so teh cat ");
    expect(rejected).toEqual([{ typed: "teh", newWord: false }]);
    expect(memory.blocksWord("teh")).toBe(false);
    await type("teh ");
    await tick(10);
    expect(value(el)).toBe("so teh cat the ");
    expect(daemon.sent).toEqual([]);
  });

  it("does not report a typo repaired by hand", async () => {
    const { daemon } = mount(AREA, { learnFromEdits: false });
    await type("becuase ");
    for (let i = 0; i < 5; i++) {
      backspace();
      await tick(30);
    }
    await type("ause ");
    await tick(10);
    expect(daemon.sent).toEqual([]);
  });
});

describe("learning from corrections by hand", () => {
  async function retype(first: string, deletes: number, second: string) {
    const rig = mount(AREA);
    await type(first);
    for (let i = 0; i < deletes; i++) {
      backspace();
      await tick(30);
    }
    await type(second);
    await tick(10);
    return rig;
  }

  it("reports a typo the user repaired", async () => {
    const { daemon } = await retype("becuase ", 5, "ause ");
    expect(daemon.sent).toEqual([{ typed_before_backspace: "becuase", typed_after_backspace: "because", typed_before_complete: true }]);
  });

  it("marks a word that was abandoned halfway", async () => {
    const { daemon } = await retype("wrol", 3, "orld ");
    expect(daemon.sent).toEqual([{ typed_before_backspace: "wrol", typed_after_backspace: "world", typed_before_complete: false }]);
  });

  it("ignores a change of mind", async () => {
    const { daemon } = await retype("cat ", 4, "elephant ");
    expect(daemon.sent).toEqual([]);
  });

  it("learns from Ctrl+Z on a fix", async () => {
    const { el, daemon } = mount(AREA);
    await type("teh ");
    await tick(200);
    el.dispatchEvent(new KeyboardEvent("keydown", { key: "z", ctrlKey: true, bubbles: true }));
    (el as HTMLTextAreaElement).setRangeText("teh", 0, 3, "end");
    el.dispatchEvent(new InputEvent("input", { inputType: "historyUndo", bubbles: true }));
    expect(daemon.sent).toEqual([{ typed: "teh", suggested: "the", accepted: false, error_type: "non_word" }]);
  });

  it("still fixes a word that remains misspelled after Backspace, while leaving valid retyped words alone", async () => {
    const { el, daemon } = mount(AREA);
    daemon.single.becuse = decide("because");
    await type("I went becuase");
    for (let i = 0; i < 3; i++) {
      backspace();
      await tick(30);
    }
    await type("se ");
    await tick(10);
    expect(value(el)).toBe("I went because ");

    // Retyping a valid word protects it from real-word swaps.
    const second = mount(AREA);
    second.daemon.batch.world = decide("word", { error_type: "real_word" });
    await type("a wrol");
    for (let i = 0; i < 3; i++) {
      backspace();
      await tick(30);
    }
    await type("orld document ");
    await tick(500);
    expect(value(second.el)).toBe("a world document ");
  });
});
