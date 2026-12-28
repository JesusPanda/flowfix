import { describe, expect, it } from "vitest";
import { findField, isEligible } from "../src/eligibility";
import { decide, mount, tick, type } from "./setup";

function eligible(html: string): boolean {
  document.body.innerHTML = html;
  const field = findField(document.getElementById("f"));
  return field !== null && isEligible(field);
}

describe("fields", () => {
  it.each([
    "<textarea id=f></textarea>",
    "<input id=f>",
    "<input id=f type=search>",
    "<input id=f name=subject autocomplete=off>",
    "<div id=f contenteditable></div>",
    "<div id=f contenteditable=plaintext-only></div>",
    "<div contenteditable><p id=f></p></div>",
    "<textarea id=f name=passage></textarea>",
  ])("reads %s", (html) => expect(eligible(html)).toBe(true));

  it.each([
    ...["password", "email", "url", "number", "tel", "date", "time", "datetime-local", "month", "week", "checkbox"].map((t) => `<input id=f type=${t}>`),
    ...["cc-number", "cc-csc", "one-time-code", "username", "current-password", "new-password", "section-x billing cc-name", "email"].map(
      (a) => `<input id=f autocomplete="${a}">`,
    ),
    "<textarea id=f autocomplete=one-time-code></textarea>",
    "<input id=f name=userPassword>",
    "<input id=f id=api_key name=api_key>",
    "<input id=f aria-label='Recovery code'>",
    "<input id=f placeholder='Card number'>",
    "<input id=f name=user_name>",
    "<input id=f inputmode=numeric>",
    "<input id=f pattern='[A-Z]{3}'>",
    "<input id=f list=options>",
    "<input id=f readonly>",
    "<textarea id=f disabled></textarea>",
    "<textarea id=f spellcheck=false></textarea>",
    "<section spellcheck=false><textarea id=f></textarea></section>",
    "<pre><div id=f contenteditable></div></pre>",
    "<code id=f contenteditable></code>",
    "<div class=monaco-editor><textarea id=f></textarea></div>",
    "<div class=cm-editor><div id=f contenteditable></div></div>",
    "<div class=CodeMirror><textarea id=f></textarea></div>",
    "<div class=ace_editor><textarea id=f></textarea></div>",
    "<div class=xterm><textarea id=f></textarea></div>",
    "<div contenteditable><span contenteditable=false id=f></span></div>",
    "<div id=f></div>",
  ])("stays out of %s", (html) => expect(eligible(html)).toBe(false));

  it("never reads a password field, also after it is shown as text", async () => {
    const { el, daemon } = mount('<input id="f" type="password">');
    await type("teh ");
    (el as HTMLInputElement).type = "text";
    await type("teh ");
    await tick(500);
    expect((el as HTMLInputElement).value).toBe("teh teh ");
    expect([...daemon.requests, ...daemon.batches]).toEqual([]);
  });

  it("stops when a field becomes a password field while typing", async () => {
    const { el, daemon } = mount('<input id="f">');
    await type("te");
    (el as HTMLInputElement).type = "password";
    await type("h ");
    await tick(500);
    expect(daemon.requests).toEqual([]);
  });

  it("finds a field inside a shadow root and applies the guards around its host", () => {
    document.body.innerHTML = "<div class=monaco-editor><x-a id=host></x-a></div>";
    const root = document.getElementById("host")!.attachShadow({ mode: "open" });
    root.innerHTML = "<textarea></textarea>";
    const field = findField(root.querySelector("textarea"))!;
    expect(isEligible(field)).toBe(false);
    document.body.append(document.getElementById("host")!);
    expect(isEligible(field)).toBe(true);
  });
});

describe("words", () => {
  const typo = decide("changed");
  async function asked(text: string, settings = {}): Promise<string[]> {
    const { daemon } = mount('<textarea id="f"></textarea>', settings);
    await type(text);
    await tick(500);
    return [...daemon.requests.map((r) => r.target_word), ...daemon.batches.flatMap((b) => b.words.map((w) => w.word))];
  }

  it.each([
    ["a number", "room 101a "],
    ["a date", "12-Dezz-2026 "],
    ["a URL", "https://exmaple.com/pathh "],
    ["a bare domain", "exmaple.com "],
    ["an email address", "bobb@exmaple.org "],
    ["a file name", "reportt.docx "],
    ["a path", "src/mainn "],
    ["snake_case", "my_varr "],
    ["camelCase", "myVarr "],
    ["an acronym", "NSAA "],
    ["inline code", "`gti "],
    ["a full name", "see Kaelen Vancee "],
  ])("never asks about %s", async (_name, text) => {
    const words = await asked(text);
    expect(words.filter((w) => !["see", "room", "Kaelen"].includes(w))).toEqual([]);
  });

  it("asks about a lone name but needs far more confidence", async () => {
    const { el, daemon } = mount('<textarea id="f"></textarea>');
    daemon.single.Kaeln = { ...typo, replacement: "Kaelen", confidence: 0.96 };
    await type("see Kaeln ");
    await tick(500);
    expect((el as HTMLTextAreaElement).value).toBe("see Kaeln ");
    expect(await asked("see Kaeln ", { fixObviousNameTypos: false })).not.toContain("Kaeln");
  });

  it("honours the ignore list and kept words", async () => {
    const { daemon, memory } = mount('<textarea id="f"></textarea>');
    memory.setIgnored(["Teh"]);
    memory.setRejectedWords(["wrod"]);
    await type("teh wrod ");
    await tick(500);
    expect(daemon.requests).toEqual([]);
  });
});

describe("events", () => {
  it("ignores input that no key press caused", async () => {
    const { el, daemon } = mount('<textarea id="f"></textarea>');
    for (const ch of "teh ") {
      (el as HTMLTextAreaElement).value += ch;
      el.dispatchEvent(new InputEvent("input", { inputType: "insertText", data: ch, bubbles: true }));
      await tick(20);
    }
    await tick(500);
    expect(daemon.requests).toEqual([]);
  });

  it("does nothing on a site that is switched off, and starts when it is switched on", async () => {
    const { el, daemon, site, controller } = mount('<textarea id="f"></textarea>');
    site.on = false;
    controller.refresh();
    await type("teh ");
    await tick(500);
    expect(daemon.requests).toEqual([]);
    site.on = true;
    controller.refresh();
    await type("teh ");
    await tick(10);
    expect((el as HTMLTextAreaElement).value).toBe("teh the ");
  });
});
