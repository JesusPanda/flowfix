import { isTextControl } from "./eligibility";
import { RichModel } from "./model";

export interface Edit {
  from: number;
  to: number;
  text: string;
}

export interface Snapshot {
  text: string;
  /** null unless there is a plain caret inside this field. */
  cursor: number | null;
}

/** One place the user types, reduced to text, a caret and replacements the page's own undo understands. */
export interface Field {
  readonly element: HTMLElement;
  /** Called when the content changes without an input event, as frameworks do. */
  onMutate: () => void;
  focus(): void;
  blur(): void;
  read(): Snapshot;
  /** Links, code and mentions inside a rich editor. */
  isProtected(from: number, to: number): boolean;
  /** Applies `edits` (in order, not overlapping) and puts the caret at `caret`. False if the page did not go along. */
  replace(edits: Edit[], caret: number): Promise<boolean>;
  /** DOM range for highlighting, where there is one. */
  rangeOf(from: number, to: number): Range | null;
}

export const createField = (element: HTMLElement): Field =>
  isTextControl(element) ? new TextControl(element) : new RichField(element);

export function applyEdits(text: string, edits: Edit[]): string {
  return edits.reduceRight((t, e) => t.slice(0, e.from) + e.text + t.slice(e.to), text);
}

/**
 * `execCommand` is deprecated but has no replacement: it is the only way to edit that joins the native undo
 * history and fires the trusted `input` event frameworks listen to.
 */
const insertText = (doc: Document, text: string): boolean => doc.execCommand("insertText", false, text);

const activeIn = (element: Element): Element | null => (element.getRootNode() as Document | ShadowRoot).activeElement;

class TextControl implements Field {
  onMutate = (): void => {};

  constructor(readonly element: HTMLInputElement | HTMLTextAreaElement) {}

  focus(): void {}
  blur(): void {}

  read(): Snapshot {
    const { value, selectionStart, selectionEnd } = this.element;
    const caret = selectionStart === selectionEnd && activeIn(this.element) === this.element;
    return { text: value, cursor: caret ? selectionStart : null };
  }

  isProtected(): boolean {
    return false;
  }

  rangeOf(): null {
    return null;
  }

  async replace(edits: Edit[], caret: number): Promise<boolean> {
    const { element } = this;
    const { selectionStart, selectionEnd, scrollTop, scrollLeft } = element;
    const expected = applyEdits(element.value, edits);
    if (activeIn(element) !== element || (element.maxLength >= 0 && expected.length > element.maxLength)) return false;
    for (const edit of edits.toReversed()) {
      element.setSelectionRange(edit.from, edit.to);
      if (!insertText(element.ownerDocument, edit.text)) break;
    }
    const done = element.value === expected;
    if (done) element.setSelectionRange(caret, caret);
    else element.setSelectionRange(selectionStart, selectionEnd);
    element.scrollTop = scrollTop;
    element.scrollLeft = scrollLeft;
    return done;
  }
}

class RichField implements Field {
  onMutate = (): void => {};
  private model: RichModel | null = null;
  private readonly observer = new MutationObserver(() => {
    this.model = null;
    this.onMutate();
  });

  constructor(readonly element: HTMLElement) {}

  focus(): void {
    this.model = null;
    this.observer.observe(this.element, { subtree: true, childList: true, characterData: true });
  }

  /** Editors that nobody types in are not watched. */
  blur(): void {
    this.observer.disconnect();
    this.model = null;
  }

  read(): Snapshot {
    const model = this.current();
    if (model.tooLong) return { text: "", cursor: null };
    const selection = this.selection();
    const { focusNode, focusOffset } = selection ?? {};
    const caret = selection?.isCollapsed && focusNode && this.element.contains(focusNode);
    return { text: model.text, cursor: caret ? model.locate(focusNode, focusOffset!) : null };
  }

  isProtected(from: number, to: number): boolean {
    return this.current().isProtected(from, to);
  }

  rangeOf(from: number, to: number): Range | null {
    return this.current().range(from, to);
  }

  async replace(edits: Edit[], caret: number): Promise<boolean> {
    const selection = this.selection();
    const origin = selection?.focusNode && { node: selection.focusNode, offset: selection.focusOffset };
    if (!selection || !origin) return false;
    const original = this.current().text;
    let text = original;
    for (const edit of edits.toReversed()) {
      const range = this.current().range(edit.from, edit.to);
      if (!range) break;
      this.select(selection, range.startContainer, range.startOffset, range.endContainer, range.endOffset);
      this.insert(range, edit.text);
      const expected = applyEdits(text, [edit]);
      if (!(await this.reaches(expected))) break;
      text = expected;
    }
    const now = this.current().text;
    const done = now === applyEdits(original, edits);
    // If nothing changed the caret goes back where it was. Anything else has no known right place, so leave it.
    const point = done ? this.current().caret(caret) : now === original && origin.node.isConnected ? origin : null;
    if (point) this.select(selection, point.node, point.offset, point.node, point.offset);
    return done;
  }

  /**
   * Chrome fires no `beforeinput` for `execCommand`. Editors that update their own state from it, such as Slate,
   * would keep the old word internally and send that. So announce the edit first, and only make it ourselves if
   * the editor did not take it on.
   */
  private insert(range: Range, text: string): void {
    const event = new InputEvent("beforeinput", {
      inputType: "insertReplacementText",
      data: text,
      targetRanges: [new StaticRange(range)],
      bubbles: true,
      cancelable: true,
      composed: true,
    });
    const target = range.startContainer.parentElement ?? this.element;
    if (target.dispatchEvent(event)) insertText(this.element.ownerDocument, text);
  }

  private current(): RichModel {
    if (this.observer.takeRecords().length) this.model = null;
    const whiteSpace = (): string => getComputedStyle(this.element).whiteSpace;
    return (this.model ??= new RichModel(this.element, !/^(?:pre|break-spaces)/.test(whiteSpace())));
  }

  /** Most editors update the DOM at once. Some wait for a microtask or a render. */
  private async reaches(expected: string): Promise<boolean> {
    for (const wait of [null, 0, 0, 20]) {
      if (this.current().text === expected) return true;
      await (wait === null ? Promise.resolve() : new Promise((resolve) => setTimeout(resolve, wait)));
    }
    return this.current().text === expected;
  }

  /**
   * Editors keep their own copy of the selection and refresh it on `selectionchange`, which the browser only
   * fires later. Announcing it now makes them replace the word instead of inserting at the old caret.
   */
  private select(selection: Selection, startNode: Node, start: number, endNode: Node, end: number): void {
    selection.setBaseAndExtent(startNode, start, endNode, end);
    this.element.ownerDocument.dispatchEvent(new Event("selectionchange"));
  }

  private selection(): Selection | null {
    const root = this.element.getRootNode() as (Document | ShadowRoot) & { getSelection?: () => Selection | null };
    return root.getSelection ? root.getSelection() : this.element.ownerDocument.getSelection();
  }
}
