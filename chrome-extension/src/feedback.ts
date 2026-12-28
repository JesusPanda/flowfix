import type { Field } from "./fields";
import type { Fix } from "./session";

const VISIBLE_MS = 2500;
/** Styled by content.css through `::highlight()`. Nothing is added to the page's own elements. */
const HIGHLIGHT = "flowfix-corrected";

const HOST_STYLE =
  "all: initial; position: fixed; inset: auto; margin: 0; padding: 0; border: 0; background: none; overflow: visible; pointer-events: none; z-index: 2147483647;";
const PILL_STYLE =
  "display: flex; gap: 8px; align-items: baseline; padding: 3px 9px; border-radius: 6px; white-space: nowrap; font: 12px/18px system-ui, sans-serif; color: #f4f1ea; background: #26302c; border: 1px solid #4a5a53; opacity: 0; transition: opacity 120ms;";

/** Shows what was changed, outside the page's layout and out of reach of the mouse. */
export class FixFeedback {
  private host: HTMLElement | null = null;
  private pill: HTMLElement | null = null;
  private timer: ReturnType<typeof setTimeout> | undefined;

  show(field: Field, fixes: Fix[]): void {
    this.clear();
    const { host, pill } = this.elements();
    pill.replaceChildren(
      this.span(fixes.map((f) => `${f.original} → ${f.replacement}`).join(", ")),
      this.span("Backspace to undo", "color: #a9b8b0;"),
    );
    if (!host.isConnected) document.documentElement.append(host);
    // The top layer keeps it visible above modal dialogs.
    host.showPopover?.();
    const box = field.element.getBoundingClientRect();
    const { width, height } = pill.getBoundingClientRect();
    const above = box.top - height - 6;
    host.style.left = `${clamp(box.right - width, 8, innerWidth - width - 8)}px`;
    host.style.top = `${clamp(above >= 8 ? above : box.bottom + 6, 8, innerHeight - height - 8)}px`;
    pill.style.opacity = "1";

    const ranges = fixes.map((f) => field.rangeOf(f.from, f.to)).filter((r) => r !== null);
    if (ranges.length && typeof Highlight !== "undefined") CSS.highlights.set(HIGHLIGHT, new Highlight(...ranges));
    this.timer = setTimeout(() => this.clear(), VISIBLE_MS);
  }

  clear(): void {
    clearTimeout(this.timer);
    if (typeof Highlight !== "undefined") CSS.highlights.delete(HIGHLIGHT);
    if (!this.host?.isConnected) return;
    this.pill!.style.opacity = "0";
    this.host.remove();
  }

  private elements(): { host: HTMLElement; pill: HTMLElement } {
    if (!this.host || !this.pill) {
      this.host = document.createElement("flowfix-notice");
      this.host.style.cssText = HOST_STYLE;
      this.host.popover = "manual";
      this.host.ariaHidden = "true";
      this.pill = document.createElement("div");
      // Set through the CSSOM, which a page's content security policy does not restrict.
      this.pill.style.cssText = PILL_STYLE;
      this.host.attachShadow({ mode: "closed" }).append(this.pill);
    }
    return { host: this.host, pill: this.pill };
  }

  private span(text: string, style = ""): HTMLElement {
    const span = document.createElement("span");
    span.textContent = text;
    span.style.cssText = style;
    return span;
  }
}

const clamp = (value: number, low: number, high: number): number => Math.max(low, Math.min(value, high));
