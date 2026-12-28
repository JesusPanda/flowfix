import { describe, expect, it } from "vitest";
import { RichModel } from "../src/model";
import { backspace, decide, mount, tick, type } from "./setup";

const EDITOR = '<div id="f" contenteditable="true" tabindex="0"><p><br></p></div>';

function focusAt(el: HTMLElement, selector: string): void {
  const node = selector === "" ? el : el.querySelector(selector)!;
  document.getSelection()!.selectAllChildren(node);
  document.getSelection()!.collapseToEnd();
  document.dispatchEvent(new Event("selectionchange"));
}

describe("contenteditable", () => {
  it("fixes a word, keeps the caret and leaves the markup alone", async () => {
    const { el } = mount('<div id="f" contenteditable="true" tabindex="0"><p><b>Hi</b> there</p><p><br></p></div>');
    focusAt(el, "p:last-child");
    await type("I saw teh ");
    await tick(10);
    expect(el.innerHTML).toBe("<p><b>Hi</b> there</p><p>I saw the </p>");
    const { focusNode, focusOffset, isCollapsed } = document.getSelection()!;
    expect([focusNode!.textContent, focusOffset, isCollapsed]).toEqual(["I saw the ", 10, true]);
    await type("cat");
    expect(el.lastElementChild!.textContent).toBe("I saw the cat");
  });

  it("sends earlier paragraphs as context", async () => {
    const { el, daemon } = mount('<div id="f" contenteditable="true" tabindex="0"><p>First line</p><p><br></p></div>');
    focusAt(el, "p:last-child");
    await type("teh ");
    await tick(10);
    expect(daemon.requests[0]!.text_before).toBe("First line\n");
  });

  it("takes a fix back with Backspace", async () => {
    const { el, daemon } = mount(EDITOR);
    focusAt(el, "p");
    await type("so teh ");
    await tick(200);
    expect(el.textContent).toBe("so the ");
    expect(backspace()).toBe(false);
    await tick(10);
    expect(el.textContent).toBe("so teh ");
    expect(document.getSelection()!.focusOffset).toBe(7);
    expect(daemon.sent).toHaveLength(1);
  });

  it("fixes a real word later in a formatted sentence", async () => {
    const { el, daemon } = mount(EDITOR);
    focusAt(el, "p");
    daemon.batch.world = decide("word", { error_type: "real_word" });
    await type("a world document ");
    await tick(10);
    expect(el.textContent).toBe("a word document ");
  });

  it("lets an editor make the change itself when it handles beforeinput", async () => {
    const { el } = mount(EDITOR);
    focusAt(el, "p");
    const seen: string[] = [];
    el.addEventListener("beforeinput", (e) => {
      if (e.inputType !== "insertReplacementText") return;
      e.preventDefault();
      seen.push(e.data!);
      // Like a framework that renders in a microtask.
      queueMicrotask(() => (el.querySelector("p")!.firstChild as Text).replaceData(0, 3, e.data!));
    });
    await type("teh ");
    await tick(50);
    expect(el.textContent).toBe("the ");
    expect(seen).toEqual(["the"]);
  });

  it("puts the caret back when the editor refuses the change", async () => {
    const { el, fixed } = mount(EDITOR);
    focusAt(el, "p");
    el.addEventListener("beforeinput", (e) => e.inputType === "insertReplacementText" && e.preventDefault());
    await type("teh ");
    await tick(100);
    expect(el.textContent).toBe("teh ");
    expect(document.getSelection()!.isCollapsed).toBe(true);
    expect(document.getSelection()!.focusOffset).toBe(4);
    expect(fixed).toEqual([]);
  });

  it("drops a reply after the editor changed its content by itself", async () => {
    const { el, daemon } = mount(EDITOR);
    focusAt(el, "p");
    daemon.delay = 50;
    await type("teh ");
    el.append(document.createElement("p"));
    el.lastElementChild!.textContent = "from someone else";
    await tick(100);
    expect(el.firstElementChild!.textContent).toBe("teh ");
  });

  it.each(["code", "pre", "a href='/x'", "span spellcheck='false'"])("leaves <%s> alone", async (tag) => {
    const { el, daemon } = mount(`<div id="f" contenteditable="true" tabindex="0"><p>x <${tag}>so </${tag.split(" ")[0]}></p></div>`);
    focusAt(el, tag.split(" ")[0]!);
    await type("teh ");
    await tick(500);
    expect(el.textContent).toBe("x so teh ");
    expect(daemon.requests).toEqual([]);
  });
});

describe("reading rich text", () => {
  const model = (html: string, collapses = true): RichModel => {
    const host = document.createElement("div");
    host.innerHTML = html;
    return new RichModel(host, collapses);
  };

  it.each([
    ["paragraphs", "<p>a</p><p>b</p>", "a\nb"],
    ["nested blocks", "<div><div>a</div></div><div><div>b</div></div>", "a\nb"],
    ["Chrome's first line without a block", "a<div>b</div>", "a\nb"],
    ["an empty paragraph", "<p>a</p><p><br></p><p>b</p>", "a\n\nb"],
    ["a line break", "a<br>b", "a\nb"],
    ["a line break that only holds the line open", "<p>a<br></p><p>b</p>", "a\nb"],
    ["markup indentation", "\n  <p>a</p>\n  <p>b</p>\n", "a\nb"],
    ["non-breaking spaces", "a&nbsp;b", "a b"],
    ["an emoji image", 'a <img alt=":)"> b', "a \uFFFC b"],
    ["a mention", 'hi <span contenteditable="false">@Bo</span> x', "hi \uFFFC x"],
    ["Slate's empty line", '<div><span data-slate-placeholder="true" contenteditable="false">Write</span><span>\uFEFF<br></span></div>', ""],
  ])("%s", (_name, html, expected) => {
    expect(model(html).text).toBe(expected);
  });

  it("maps every caret position back to the DOM", () => {
    const html = "<p>one <b>two</b></p><p><br></p><ul><li>three</li></ul>four<br><br>";
    const m = model(html);
    expect(m.text).toBe("one two\n\nthree\nfour\n");
    for (let at = 0; at <= m.text.length; at++) {
      const point = m.caret(at)!;
      expect(m.locate(point.node, point.offset), `position ${at}`).toBe(at);
    }
  });

  it("finds a word that spans several nodes", () => {
    const range = model("<p>a t<i>e</i>h b</p>").range(2, 5)!;
    expect(range.toString()).toBe("teh");
  });
});
