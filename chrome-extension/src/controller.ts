import { findField, isEligible } from "./eligibility";
import { createField } from "./fields";
import { FieldSession, type Host, type Intent } from "./session";

/** An input event this long after the last key press was not caused by it. */
const KEY_TO_INPUT_MS = 1000;

/** Routes page events to the field being typed in. One per frame. */
export class Controller {
  private readonly sessions = new WeakMap<HTMLElement, FieldSession>();
  private active: FieldSession | null = null;
  private lastKeyAt = -Infinity;
  private readonly listeners = new AbortController();

  constructor(
    private readonly host: Host,
    /** Whether FlowFix may run on this site right now. */
    private readonly allowed: () => boolean,
    /** Replaced in tests, where no event is ever trusted. */
    private readonly isTrusted: (event: Event) => boolean = (event) => event.isTrusted,
  ) {
    // Capture on the window comes before any handler of the page, which may stop the event.
    const on = <K extends keyof WindowEventMap>(type: K, handler: (event: WindowEventMap[K]) => void): void =>
      window.addEventListener(type, handler, { capture: true, signal: this.listeners.signal });
    on("focusin", (e) => this.activate(e.composedPath()[0]));
    on("focusout", () => this.deactivate());
    on("keydown", (e) => this.onKey(e));
    on("beforeinput", (e) => {
      this.activate(e.composedPath()[0]);
      this.active?.expect(this.intent(e));
    });
    on("input", (e) => this.active?.changed(this.intent(e as InputEvent)));
    on("compositionstart", () => this.active?.setComposing(true));
    on("compositionend", () => this.active?.setComposing(false));
    document.addEventListener("selectionchange", () => this.active?.selectionChanged(), {
      capture: true,
      signal: this.listeners.signal,
    });
    this.refresh();
  }

  /** Call after settings change. */
  refresh(): void {
    let focused = document.activeElement;
    while (focused?.shadowRoot?.activeElement) focused = focused.shadowRoot.activeElement;
    this.activate(focused);
  }

  destroy(): void {
    this.listeners.abort();
    this.deactivate();
  }

  private activate(target: EventTarget | null | undefined): void {
    const element = findField(target);
    // Checked every time, because a page can turn a field into a password or code field at any moment.
    if (!element || !this.allowed() || !isEligible(element)) return this.deactivate();
    if (this.active?.field.element === element) return;
    this.deactivate();
    let session = this.sessions.get(element);
    if (!session) this.sessions.set(element, (session = new FieldSession(createField(element), this.host)));
    this.active = session;
    session.focus();
  }

  private deactivate(): void {
    this.active?.blur();
    this.active = null;
  }

  private intent(event: InputEvent): Intent {
    return {
      type: event.inputType ?? "",
      composing: event.isComposing,
      // A page can make trusted input events through execCommand, but it cannot fake a key press.
      byUser: this.isTrusted(event) && performance.now() - this.lastKeyAt < KEY_TO_INPUT_MS,
    };
  }

  private onKey(event: KeyboardEvent): void {
    if (!this.isTrusted(event)) return;
    this.lastKeyAt = performance.now();
    if (event.isComposing || !this.active) return;
    const { key, ctrlKey, metaKey, altKey, shiftKey } = event;
    const plain = !ctrlKey && !metaKey && !altKey && !shiftKey;
    if (key === "Backspace" && plain && this.active.undoArmed()) {
      event.preventDefault();
      event.stopImmediatePropagation();
      return;
    }
    // Many editors handle these keys themselves and cancel them, so no input event would say what happened.
    const type =
      key === "Backspace" ? (ctrlKey || altKey ? "deleteWordBackward" : "deleteContentBackward")
      : key === "Enter" && !ctrlKey && !metaKey && !altKey ? "insertParagraph"
      : key.toLowerCase() === "z" && (ctrlKey || metaKey) && !altKey && !shiftKey ? "historyUndo"
      : null;
    if (type) this.active.expect({ type, composing: false, byUser: true });
  }
}
