import { afterEach, describe, expect, it, vi } from "vitest";
import { FixFeedback } from "../src/feedback";
import type { Field } from "../src/fields";
import type { Fix } from "../src/session";

const makeFix = (overrides: Partial<Fix> = {}): Fix => ({
  id: 1,
  from: 6,
  to: 9,
  original: "teh",
  replacement: "the",
  errorType: "non_word",
  ...overrides,
});

function domRect(left: number, top: number, width: number, height: number): DOMRect {
  return {
    left,
    top,
    width,
    height,
    right: left + width,
    bottom: top + height,
    x: left,
    y: top,
    toJSON: () => ({}),
  };
}

function makeRichField(rect: DOMRect): Field {
  const el = document.createElement("div");
  el.contentEditable = "true";
  el.textContent = "I saw the ";
  document.body.append(el);
  el.getBoundingClientRect = () => domRect(10, 10, 400, 40);

  const range = {
    startContainer: el.firstChild!,
    getClientRects: () => [rect] as unknown as DOMRectList,
  } as unknown as Range;

  return {
    element: el,
    onMutate: () => {},
    focus: () => {},
    blur: () => {},
    read: () => ({ text: el.textContent ?? "", cursor: 10 }),
    isProtected: () => false,
    replace: async () => true,
    rangeOf: () => range,
  };
}

describe("FixFeedback", () => {
  afterEach(() => {
    document.body.innerHTML = "";
    document.querySelectorAll("flowfix-highlight, flowfix-notice").forEach((el) => el.remove());
    vi.useRealTimers();
  });

  it("renders an inline highlight host without any floating notice pill", () => {
    vi.useFakeTimers();
    const feedback = new FixFeedback();
    const field = makeRichField(domRect(50, 16, 24, 18));

    feedback.show(field, [makeFix()]);

    expect(document.querySelectorAll("flowfix-notice").length).toBe(0);
    expect(document.querySelectorAll("flowfix-highlight").length).toBe(1);

    // Auto-removes after the 2.5s fade finishes.
    vi.advanceTimersByTime(2500);
    expect(document.querySelectorAll("flowfix-highlight").length).toBe(0);
  });

  it("lets earlier highlights finish fading when a second fix arrives", () => {
    vi.useFakeTimers();
    const feedback = new FixFeedback();
    const field = makeRichField(domRect(50, 16, 24, 18));

    feedback.show(field, [makeFix({ id: 1 })]);
    vi.advanceTimersByTime(1000);
    feedback.show(field, [makeFix({ id: 2 })]);

    // First fix expires at 2500ms, second stays until 3500ms.
    vi.advanceTimersByTime(1600);
    expect(document.querySelectorAll("flowfix-highlight").length).toBe(1);

    vi.advanceTimersByTime(1000);
    expect(document.querySelectorAll("flowfix-highlight").length).toBe(0);
  });

  it("clears all active highlights immediately on undo", () => {
    vi.useFakeTimers();
    const feedback = new FixFeedback();
    const field = makeRichField(domRect(50, 16, 24, 18));

    feedback.show(field, [makeFix()]);
    expect(document.querySelectorAll("flowfix-highlight").length).toBe(1);

    feedback.clear();
    expect(document.querySelectorAll("flowfix-highlight").length).toBe(0);
  });
});
