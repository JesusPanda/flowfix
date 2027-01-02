// @vitest-environment jsdom
import { history, undo } from "@codemirror/commands";
import { EditorState } from "@codemirror/state";
import { EditorView, runScopeHandlers } from "@codemirror/view";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { DEFAULT_SETTINGS, type FlowFixSettings } from "../src/config";
import { createFlowFixEditor, HIGHLIGHT_MS, IDLE_RETRY_MS, type Daemon, type FlowFixEditor } from "../src/editor";
import { docVersion } from "../src/fixes";
import { Memory } from "../src/memory";
import type { BatchRequest, CorrectRequest, Decision, Feedback } from "../src/protocol";

const KEY_GAP = 120;

// jsdom has no layout engine, and CodeMirror measures text.
Range.prototype.getClientRects = () => [] as unknown as DOMRectList;

/** Answers after `latency` ms, like a real daemon would. */
class FakeDaemon implements Daemon {
  available = true;
  latency = 20;
  nonWords: Record<string, string> = { teh: "the", Teh: "The", becuase: "because", Henrikson: "Hendrickson" };
  realWords: Record<string, { to: string; needs: string }> = { world: { to: "word", needs: "document" } };
  confidence = 0.99;
  singles: CorrectRequest[] = [];
  batches: BatchRequest[] = [];
  sent: Feedback[] = [];

  private judge(word: string, after: string): Decision {
    if (this.nonWords[word]) {
      return { action: "replace", replacement: this.nonWords[word], confidence: this.confidence, reason: "non_word:test" };
    }
    const real = this.realWords[word];
    if (real && after.includes(real.needs)) {
      return { action: "replace", replacement: real.to, confidence: this.confidence, reason: "real_word:test" };
    }
    return { action: "keep", confidence: 1, reason: "known_word" };
  }
  private wait = () => new Promise((r) => setTimeout(r, this.latency));

  async correct(r: CorrectRequest) {
    this.singles.push(r);
    await this.wait();
    return { doc_version: r.doc_version, latency_ms: 1, ...this.judge(r.target_word, r.text_after) };
  }
  async correctBatch(r: BatchRequest) {
    this.batches.push(r);
    await this.wait();
    const tail = (i: number) => r.words.slice(i).map((w, j) => (j ? w.word : "") + w.gap_after).join("") + r.text_after;
    return {
      doc_version: r.doc_version,
      latency_ms: 1,
      results: r.words.map((w, i) => ({ id: w.id, ...this.judge(w.word, tail(i)) })),
    };
  }
  feedback(f: Feedback) {
    this.sent.push(f);
  }
}

let daemon: FakeDaemon;
let settings: FlowFixSettings;
let memory: Memory;
let flowfix: FlowFixEditor;
let view: EditorView;
let fixed: number;
let saved: string[];

const stateOf = (doc: string, cursor = doc.length) =>
  EditorState.create({ doc, selection: { anchor: cursor }, extensions: [history(), flowfix.extension] });

function open(doc = "", cursor = doc.length): void {
  view?.destroy();
  view = new EditorView({ state: stateOf(doc, cursor), parent: document.body });
}
const text = () => view.state.doc.toString();
const wait = (ms: number) => vi.advanceTimersByTimeAsync(ms);
const settle = () => wait(IDLE_RETRY_MS + 200);

function insert(chars: string, userEvent = "input.type"): void {
  const { from, to } = view.state.selection.main;
  view.dispatch({ changes: { from, to, insert: chars }, selection: { anchor: from + chars.length }, userEvent });
}
async function type(chars: string, gap = KEY_GAP): Promise<void> {
  for (const ch of chars) {
    insert(ch, ch === "\n" ? "input" : "input.type");
    await wait(gap);
  }
}
const pressBackspace = () => runScopeHandlers(view, new KeyboardEvent("keydown", { key: "Backspace" }), "editor");
/** Backspace as the editor would handle it: FlowFix first, then a plain deletion. */
async function backspace(times = 1, gap = KEY_GAP): Promise<void> {
  for (let i = 0; i < times; i++) {
    if (!pressBackspace()) {
      const { head } = view.state.selection.main;
      view.dispatch({ changes: { from: head - 1, to: head }, userEvent: "delete.backward" });
    }
    await wait(gap);
  }
}
const moveTo = (anchor: number) => view.dispatch({ selection: { anchor }, userEvent: "select" });

beforeEach(() => {
  vi.useFakeTimers();
  daemon = new FakeDaemon();
  settings = { ...DEFAULT_SETTINGS };
  memory = new Memory();
  fixed = 0;
  saved = [];
  flowfix = createFlowFixEditor({
    settings,
    memory,
    daemon,
    onFixed: (n) => void (fixed += n),
    onRejected: (word, isNew) => void (isNew && saved.push(word)),
  });
  open();
});
afterEach(() => {
  view.destroy();
  vi.useRealTimers();
});

describe("fast check", () => {
  it("fixes the finished word and keeps the cursor in place", async () => {
    await type("I saw teh ");
    expect(text()).toBe("I saw the ");
    expect(view.state.selection.main.head).toBe(10);
    expect(fixed).toBe(1);
    expect(daemon.singles.at(-1)).toMatchObject({ text_before: "I saw ", target_word: "teh", text_after: " ", mode: "space" });
    expect(daemon.singles.at(-1)!.keystroke_ms).toEqual([120, 120, 120]);
  });
  it("fires on punctuation, and not again at the following space", async () => {
    await type("yes becuase, ");
    expect(text()).toBe("yes because, ");
    expect(daemon.singles.filter((r) => r.target_word.startsWith("bec"))).toHaveLength(1);
  });
  it("waits at a full stop, which could be a domain", async () => {
    await type("see teh.");
    expect(text()).toBe("see teh.");
    await type(" ");
    expect(text()).toBe("see the. ");
  });
  it("never sends anything from code, math, links or tags", async () => {
    for (const s of ["`teh ", "$x teh ", "[[teh ", "```\nteh ", "https://a.b/teh ", "#teh "]) {
      open();
      daemon.singles = [];
      daemon.batches = [];
      await type(s);
      await settle();
      expect(text()).toBe(s);
      expect([...daemon.singles.map((r) => r.target_word), ...daemon.batches.flatMap((b) => b.words.map((w) => w.word))]).not.toContain("teh");
    }
  });
});

describe("delayed check", () => {
  it("fixes a real word once its right context exists", async () => {
    await type("I wrote a world ");
    expect(text()).toBe("I wrote a world ");
    await type("document ");
    expect(text()).toBe("I wrote a word document ");
    expect(view.state.selection.main.head).toBe(text().length);
  });
  it("stops looking past the configured distance", async () => {
    settings.delayedWords = 1;
    await type("my world big old document ");
    await settle();
    expect(text()).toBe("my world big old document ");
  });
  it("re-checks a finished line on Enter", async () => {
    await type("a world document\n");
    expect(text()).toBe("a word document\n");
    expect(daemon.batches.at(-1)!.mode).toBe("paragraph");
    expect(view.state.selection.main.head).toBe(text().length);
  });
  it("respects the real-word toggle and threshold", async () => {
    settings.fixRealWords = false;
    await type("a world document ");
    expect(daemon.batches).toHaveLength(0);
    settings.fixRealWords = true;
    daemon.confidence = 0.85;
    open();
    await type("a world document ");
    expect(text()).toBe("a world document ");
  });
});

describe("stale replies", () => {
  it("drops a reply when the user has typed since, then retries after a pause", async () => {
    daemon.latency = 50;
    await type("teh cat", 30);
    await wait(100);
    expect(text()).toBe("teh cat");
    expect(fixed).toBe(0);
    await settle();
    expect(text()).toBe("the cat");
    expect(view.state.selection.main.head).toBe(7);
  });
  it("drops a reply that echoes another version", async () => {
    daemon.correct = async (r) => ({ doc_version: r.doc_version - 1, latency_ms: 1, action: "replace", replacement: "the", confidence: 1, reason: "non_word" });
    daemon.available = true;
    insert("teh");
    insert(" ");
    await wait(10);
    expect(text()).toBe("teh ");
  });
  it("never reuses a version when Obsidian swaps in another note", async () => {
    const before = docVersion(view.state);
    insert("teh");
    insert(" ");
    await wait(5); // request in flight
    view.setState(stateOf("abcdefgh"));
    expect(docVersion(view.state)).toBeGreaterThan(before + 2);
    await settle();
    expect(text()).toBe("abcdefgh");
  });
  it("applies nothing after the editor closes", async () => {
    insert("teh");
    insert(" ");
    await wait(5);
    view.destroy();
    await expect(settle()).resolves.not.toThrow();
  });
});

describe("what the user did on purpose", () => {
  it("leaves old text alone", async () => {
    open("teh world ");
    await type("document ");
    await settle();
    expect(text()).toBe("teh world document ");
  });
  it("leaves a word alone when the user went back to edit it", async () => {
    open("the cat sat", 2);
    await backspace(1);
    await type("");
    moveTo(1);
    await type("eh ");
    await settle();
    expect(text()).toContain("teh ");
    expect(fixed).toBe(0);
  });
  it("leaves a retyped word alone but fixes the ones after it", async () => {
    open("one cat two", 4);
    view.dispatch({ selection: { anchor: 4, head: 7 } });
    await type("teh teh ");
    expect(text()).toBe("one teh the  two");
  });
  it("leaves pasted text alone", async () => {
    insert("teh ", "input.paste");
    await settle();
    expect(text()).toBe("teh ");
  });
  it("does nothing during IME composition", async () => {
    await type("teh");
    insert(" ", "input.type.compose");
    await wait(100);
    expect(daemon.singles).toHaveLength(0);
  });
  it("does nothing with several cursors, when disabled, or offline", async () => {
    settings.enabled = false;
    await type("teh ");
    settings.enabled = true;
    daemon.available = false;
    await type("teh ");
    await settle();
    expect(text()).toBe("teh teh ");
    expect(daemon.singles).toHaveLength(0);
  });
  it("needs near certainty for a lone name, and never touches a full one", async () => {
    daemon.confidence = 0.95;
    await type("we met Henrikson today ");
    expect(text()).toBe("we met Henrikson today ");
    daemon.confidence = 0.99;
    open();
    await type("we met Henrikson today ");
    expect(text()).toBe("we met Hendrickson today ");
    open();
    daemon.singles = [];
    await type("we met Kaelen Henrikson today ");
    expect(text()).toBe("we met Kaelen Henrikson today ");
  });
  it("ignores replacements that are not a plain word", async () => {
    for (const bad of ["the\nx", "", "<b>", "thethethe"]) {
      daemon.nonWords = { teh: bad };
      open();
      await type("teh ");
      expect(text()).toBe("teh ");
    }
  });
});

describe("undo", () => {
  it("Backspace restores the word, keeps the space, and tells the daemon", async () => {
    await type("I saw teh ");
    await backspace();
    expect(text()).toBe("I saw teh ");
    expect(view.state.selection.main.head).toBe(10);
    expect(daemon.sent).toEqual([{ typed: "teh", suggested: "the", accepted: false, error_type: "non_word" }]);
    expect(saved).toEqual(["teh"]);
    // It stays that way, here and further on.
    await type("teh cat ");
    await settle();
    expect(text()).toBe("I saw teh teh cat ");
  });
  it("Backspace leaves a late fix to an earlier word alone", async () => {
    await type("a world document ");
    await wait(100);
    expect(text()).toBe("a word document ");
    await backspace(4);
    expect(text()).toBe("a word docum");
    expect(daemon.sent).toEqual([]);
    expect(saved).toEqual([]);
  });
  it("Ctrl+Z undoes a delayed fix, without banning the word elsewhere", async () => {
    await type("a world document ");
    await wait(100);
    undo(view);
    expect(text()).toBe("a world document ");
    expect(daemon.sent[0]).toMatchObject({ typed: "world", suggested: "word", error_type: "real_word" });
    expect(saved).toEqual([]);
    await type("ok ");
    await settle();
    expect(text()).toBe("a world document ok ");
    expect(memory.blocksWord("world")).toBe(false);
  });
  it("a second Backspace deletes normally", async () => {
    await type("teh ");
    await backspace(2);
    expect(text()).toBe("teh");
  });
  it("Backspace is a normal Backspace once the user has typed on, moved away, or waited", async () => {
    await type("teh c");
    await backspace();
    expect(text()).toBe("the ");
    open();
    await type("teh ");
    moveTo(0);
    moveTo(4);
    await backspace();
    expect(text()).toBe("the");
    open();
    await type("teh ");
    await wait(10_000);
    await backspace();
    expect(text()).toBe("the");
  });
  it("ignores a Backspace that was already on its way when the fix landed", async () => {
    insert("teh");
    insert(" ");
    await wait(30);
    expect(text()).toBe("the ");
    await backspace();
    expect(text()).toBe("the");
  });
  it("Ctrl+Z takes back only the fix and counts as a rejection", async () => {
    await type("I saw teh ");
    undo(view);
    expect(text()).toBe("I saw teh ");
    expect(daemon.sent).toMatchObject([{ typed: "teh", suggested: "the", accepted: false }]);
    await type("cat ");
    await settle();
    expect(text()).toBe("I saw teh cat ");
  });
  it("the command undoes the latest fix even after more typing, then the one before", async () => {
    await type("teh cat becuase dogs run ");
    expect(text()).toBe("the cat because dogs run ");
    expect(flowfix.undoLast(view)).toBe(true);
    expect(text()).toBe("the cat becuase dogs run ");
    expect(flowfix.undoLast(view)).toBe(true);
    expect(text()).toBe("teh cat becuase dogs run ");
    expect(flowfix.undoLast(view)).toBe(false);
  });
});

describe("learning from Backspace", () => {
  it("reports a retyped word once, and leaves the result alone", async () => {
    daemon.nonWords = {};
    await type("I recieve ");
    await backspace(6);
    await type("ceive ");
    expect(text()).toBe("I receive ");
    expect(daemon.sent).toEqual([
      { typed_before_backspace: "recieve", typed_after_backspace: "receive", typed_before_complete: true },
    ]);
    await type("it ");
    await settle();
    expect(daemon.batches.flatMap((b) => b.words.map((w) => w.word))).not.toContain("receive");
  });
  it("marks a word abandoned halfway as incomplete", async () => {
    await type("wrol");
    await backspace(3);
    await type("orld ");
    expect(daemon.sent).toMatchObject([{ typed_before_backspace: "wrol", typed_after_backspace: "world", typed_before_complete: false }]);
  });
  it("ignores changes of mind, rewrites, code, and edits elsewhere", async () => {
    await type("cat ");
    await backspace(4);
    await type("horse ");
    await type("one two ");
    await backspace(8);
    await type("three ");
    await type("`tset ");
    await backspace(4);
    await type("est ");
    expect(daemon.sent).toEqual([]);
    open("old wrod", 8);
    await backspace(2);
    await type("rd ");
    expect(daemon.sent).toEqual([]);
  });
  it("still fixes a word that remains misspelled after Backspace, while leaving valid retyped words alone", async () => {
    daemon.nonWords = { becuse: "because", reaserh: "research" };
    // Mid-word reflexive Backspace that still ends in a non-word.
    await type("I went becuase");
    await backspace(3);
    await type("se ");
    expect(text()).toBe("I went because ");

    // Backspace that ends in a real word must NOT be swapped by real-word correction.
    open();
    await type("a wrol");
    await backspace(3);
    await type("orld document ");
    await settle();
    expect(text()).toBe("a world document ");

    // Backspacing into an existing misspelled word and leaving it still misspelled fixes it, without touching older words.
    open("teh reasehrh", 12);
    await backspace(3);
    await type("rh ");
    expect(text()).toBe("teh research ");
  });
});

describe("with learning switched off", () => {
  beforeEach(() => void (settings.learnFromEdits = false));

  it("an undone fix stays undone there, but nothing is remembered", async () => {
    await type("I saw teh ");
    await backspace();
    expect(text()).toBe("I saw teh ");
    await type("cat ");
    await settle();
    expect(text()).toBe("I saw teh cat ");
    expect(saved).toEqual([]);
    expect(daemon.sent).toEqual([]);
    await type("and teh ");
    expect(text()).toBe("I saw teh cat and the ");
  });
  it("does not report retyped words", async () => {
    daemon.nonWords = {};
    await type("I recieve ");
    await backspace(6);
    await type("ceive ");
    expect(text()).toBe("I receive ");
    expect(daemon.sent).toEqual([]);
  });
  it("still respects words kept earlier", async () => {
    memory.setRejectedWords(["teh"]);
    await type("teh ");
    await settle();
    expect(text()).toBe("teh ");
  });
});

describe("highlight", () => {
  it("marks the fix, then clears it", async () => {
    await type("teh ");
    expect(view.dom.querySelector(".flowfix-corrected")?.textContent).toBe("the");
    await wait(HIGHLIGHT_MS);
    expect(view.dom.querySelector(".flowfix-corrected")).toBeNull();
    expect(flowfix.undoLast(view)).toBe(true);
  });
  it("can be switched off", async () => {
    settings.highlightFixes = false;
    await type("teh ");
    expect(text()).toBe("the ");
    expect(view.dom.querySelector(".flowfix-corrected")).toBeNull();
  });
});
