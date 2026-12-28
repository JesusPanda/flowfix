import { isTextControl } from "./eligibility";
import type { Field } from "./fields";
import type { Fix } from "./session";

const VISIBLE_MS = 2500;
const HIGHLIGHT_FROM = "rgba(47, 158, 120, 0.28)";
const HIGHLIGHT_TO = "rgba(47, 158, 120, 0)";
const REDUCED_MOTION_UNDERLINE = "2px solid rgba(47, 158, 120, 0.85)";
const PAD_X = 1;

const HOST_STYLE =
  "all: initial; position: fixed; inset: 0; width: 0; height: 0; margin: 0; padding: 0; border: 0; background: none; overflow: visible; pointer-events: none; z-index: 2147483647;";

const MARK_BASE_STYLE =
  "position: fixed; pointer-events: none; box-sizing: border-box; border-radius: 3px; margin: 0; padding: 0;";

const MIRROR_PROPS = [
  "font",
  "fontFamily",
  "fontSize",
  "fontWeight",
  "fontStyle",
  "fontVariant",
  "fontStretch",
  "lineHeight",
  "letterSpacing",
  "wordSpacing",
  "textTransform",
  "textIndent",
  "textAlign",
  "tabSize",
  "direction",
] as const;

interface Rect {
  left: number;
  top: number;
  width: number;
  height: number;
}

interface ClipBox {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

interface ActiveHighlight {
  element: HTMLElement;
  range: Range | null;
  baseRects: Rect[];
  originLeft: number;
  originTop: number;
  originScrollLeft: number;
  originScrollTop: number;
  marks: HTMLSpanElement[];
  timer: ReturnType<typeof setTimeout>;
}

/**
 * Briefly highlights each corrected word in place and fades out smoothly, matching Obsidian's
 * `.flowfix-corrected` mark. Renders in a top-layer closed shadow root so page layout and
 * editor DOMs are never touched.
 */
export class FixFeedback {
  private host: HTMLElement | null = null;
  private shadow: ShadowRoot | null = null;
  private readonly active = new Set<ActiveHighlight>();
  private listening = false;
  private readonly onViewportChange = (): void => this.reposition();

  show(field: Field, fixes: Fix[]): void {
    const element = field.element;
    if (!element.isConnected || !fixes.length) return;
    const reducedMotion = Boolean(window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches);
    const clip = visibleBox(element);
    const box = element.getBoundingClientRect();

    for (const fix of fixes) {
      const range = field.rangeOf(fix.from, fix.to);
      const rawRects = range
        ? rectsFromDom(range.getClientRects())
        : isTextControl(element)
          ? measureTextControlRects(element, fix.from, fix.to)
          : [];
      if (!rawRects.length) continue;

      const root = this.ensureRoot();
      const marks: HTMLSpanElement[] = [];
      for (const rect of rawRects) {
        const mark = document.createElement("span");
        mark.style.cssText = MARK_BASE_STYLE;
        applyRect(mark, clipRect(padRect(rect), clip));
        if (reducedMotion) {
          mark.style.backgroundColor = "transparent";
          mark.style.borderBottom = REDUCED_MOTION_UNDERLINE;
          mark.style.borderRadius = "0";
        } else {
          mark.style.backgroundColor = HIGHLIGHT_FROM;
          mark.animate?.(
            [{ backgroundColor: HIGHLIGHT_FROM }, { backgroundColor: HIGHLIGHT_TO }],
            { duration: VISIBLE_MS, easing: "ease-out", fill: "forwards" },
          );
        }
        root.append(mark);
        marks.push(mark);
      }

      const entry: ActiveHighlight = {
        element,
        range,
        baseRects: rawRects,
        originLeft: box.left,
        originTop: box.top,
        originScrollLeft: element.scrollLeft,
        originScrollTop: element.scrollTop,
        marks,
        timer: setTimeout(() => this.removeEntry(entry), VISIBLE_MS),
      };
      this.active.add(entry);
    }

    if (this.active.size) this.attachListeners();
  }

  clear(): void {
    for (const entry of [...this.active]) this.removeEntry(entry);
  }

  private removeEntry(entry: ActiveHighlight): void {
    clearTimeout(entry.timer);
    for (const mark of entry.marks) mark.remove();
    this.active.delete(entry);
    if (!this.active.size) {
      this.detachListeners();
      if (this.host?.isConnected) this.host.remove();
    }
  }

  private reposition(): void {
    for (const entry of [...this.active]) {
      if (!entry.element.isConnected) {
        this.removeEntry(entry);
        continue;
      }
      const clip = visibleBox(entry.element);
      let currentRects: Rect[];
      if (entry.range) {
        currentRects = entry.range.startContainer.isConnected ? rectsFromDom(entry.range.getClientRects()) : [];
      } else {
        const box = entry.element.getBoundingClientRect();
        const dx = box.left - entry.originLeft - (entry.element.scrollLeft - entry.originScrollLeft);
        const dy = box.top - entry.originTop - (entry.element.scrollTop - entry.originScrollTop);
        currentRects = entry.baseRects.map((r) => ({
          left: r.left + dx,
          top: r.top + dy,
          width: r.width,
          height: r.height,
        }));
      }

      for (let i = 0; i < entry.marks.length; i++) {
        const rect = currentRects[i];
        applyRect(entry.marks[i]!, rect ? clipRect(padRect(rect), clip) : null);
      }
    }
  }

  private ensureRoot(): ShadowRoot {
    if (!this.host || !this.shadow) {
      this.host = document.createElement("flowfix-highlight");
      this.host.style.cssText = HOST_STYLE;
      this.host.popover = "manual";
      this.host.ariaHidden = "true";
      this.shadow = this.host.attachShadow({ mode: "closed" });
    }
    if (!this.host.isConnected) {
      document.documentElement.append(this.host);
      // Top layer keeps highlights visible above modal dialogs without touching page z-index stacking.
      try {
        this.host.showPopover?.();
      } catch {
        // Fallback when Popover API is unavailable or blocked.
      }
    }
    return this.shadow;
  }

  private attachListeners(): void {
    if (this.listening) return;
    this.listening = true;
    window.addEventListener("scroll", this.onViewportChange, { capture: true, passive: true });
    window.addEventListener("resize", this.onViewportChange, { passive: true });
  }

  private detachListeners(): void {
    if (!this.listening) return;
    this.listening = false;
    window.removeEventListener("scroll", this.onViewportChange, { capture: true });
    window.removeEventListener("resize", this.onViewportChange);
  }
}

function rectsFromDom(list: DOMRectList): Rect[] {
  const out: Rect[] = [];
  for (const r of Array.from(list)) {
    if (r.width > 0 && r.height > 0) out.push({ left: r.left, top: r.top, width: r.width, height: r.height });
  }
  return out;
}

function padRect(r: Rect): Rect {
  return { left: r.left - PAD_X, top: r.top, width: r.width + PAD_X * 2, height: r.height };
}

function visibleBox(element: HTMLElement): ClipBox {
  const box = element.getBoundingClientRect();
  const cs = getComputedStyle(element);
  const bl = parseFloat(cs.borderLeftWidth) || 0;
  const bt = parseFloat(cs.borderTopWidth) || 0;
  const left = Math.max(0, box.left + bl);
  const top = Math.max(0, box.top + bt);
  const innerW = element.clientWidth || Math.max(0, box.width - bl - (parseFloat(cs.borderRightWidth) || 0));
  const innerH = element.clientHeight || Math.max(0, box.height - bt - (parseFloat(cs.borderBottomWidth) || 0));
  const right = Math.min(window.innerWidth || Infinity, box.left + bl + innerW);
  const bottom = Math.min(window.innerHeight || Infinity, box.top + bt + innerH);
  return { left, top, right: Math.max(left, right), bottom: Math.max(top, bottom) };
}

function clipRect(r: Rect, clip: ClipBox): Rect | null {
  const left = Math.max(r.left, clip.left);
  const top = Math.max(r.top, clip.top);
  const right = Math.min(r.left + r.width, clip.right);
  const bottom = Math.min(r.top + r.height, clip.bottom);
  if (right <= left || bottom <= top) return null;
  return { left, top, width: right - left, height: bottom - top };
}

function applyRect(mark: HTMLSpanElement, rect: Rect | null): void {
  if (!rect) {
    mark.style.display = "none";
    return;
  }
  mark.style.display = "block";
  mark.style.left = `${rect.left}px`;
  mark.style.top = `${rect.top}px`;
  mark.style.width = `${rect.width}px`;
  mark.style.height = `${rect.height}px`;
}

/** Measures the viewport rect(s) of `value.slice(from, to)` inside a `<textarea>` or `<input>`. */
function measureTextControlRects(element: HTMLInputElement | HTMLTextAreaElement, from: number, to: number): Rect[] {
  const value = element.value;
  const start = Math.max(0, Math.min(from, value.length));
  const end = Math.max(start, Math.min(to, value.length));
  if (start === end) return [];

  const box = element.getBoundingClientRect();
  if (box.width <= 0 || box.height <= 0) return [];

  const doc = element.ownerDocument;
  const cs = getComputedStyle(element);
  const bl = parseFloat(cs.borderLeftWidth) || 0;
  const bt = parseFloat(cs.borderTopWidth) || 0;
  const br = parseFloat(cs.borderRightWidth) || 0;
  const bb = parseFloat(cs.borderBottomWidth) || 0;
  const pl = parseFloat(cs.paddingLeft) || 0;
  const pt = parseFloat(cs.paddingTop) || 0;
  const pr = parseFloat(cs.paddingRight) || 0;
  const pb = parseFloat(cs.paddingBottom) || 0;

  const clientW = element.clientWidth || Math.max(0, box.width - bl - br);
  const clientH = element.clientHeight || Math.max(0, box.height - bt - bb);
  const innerW = Math.max(1, clientW - pl - pr);
  const innerH = Math.max(0, clientH - pt - pb);
  const isInput = element.tagName === "INPUT";

  const mirror = doc.createElement("div");
  mirror.style.cssText =
    "position: fixed; top: 0; left: 0; visibility: hidden; pointer-events: none; overflow: hidden; box-sizing: content-box; margin: 0; padding: 0; border: 0;";
  for (const prop of MIRROR_PROPS) {
    mirror.style[prop] = cs[prop];
  }
  if (isInput) {
    mirror.style.whiteSpace = "pre";
    mirror.style.width = "max-content";
    mirror.style.minWidth = `${innerW}px`;
  } else {
    mirror.style.whiteSpace = "pre-wrap";
    mirror.style.width = `${innerW}px`;
    mirror.style.overflowWrap = cs.overflowWrap || "break-word";
    mirror.style.wordBreak = cs.wordBreak;
  }

  const span = doc.createElement("span");
  span.textContent = value.slice(start, end);
  mirror.append(doc.createTextNode(value.slice(0, start)), span, doc.createTextNode(value.slice(end) || "\u200b"));
  doc.documentElement.append(mirror);

  try {
    const mirrorRect = mirror.getBoundingClientRect();
    const contentLeft = box.left + bl + pl;
    const contentTop = box.top + bt + pt;
    const out: Rect[] = [];
    for (const r of Array.from(span.getClientRects())) {
      if (r.width <= 0 || r.height <= 0) continue;
      const left = contentLeft + (r.left - mirrorRect.left) - element.scrollLeft;
      const top = isInput
        ? contentTop + (innerH > r.height ? (innerH - r.height) / 2 : 0)
        : contentTop + (r.top - mirrorRect.top) - element.scrollTop;
      out.push({ left, top, width: r.width, height: r.height });
    }
    return out;
  } finally {
    mirror.remove();
  }
}
