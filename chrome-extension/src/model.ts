import { isCodeElement } from "./eligibility";

const BLOCK =
  /^(?:ADDRESS|ARTICLE|ASIDE|BLOCKQUOTE|CENTER|DD|DETAILS|DIV|DL|DT|FIELDSET|FIGCAPTION|FIGURE|FOOTER|FORM|H[1-6]|HEADER|HR|LI|MAIN|NAV|OL|P|PRE|SECTION|SUMMARY|TABLE|TBODY|TD|TFOOT|TH|THEAD|TR|UL)$/;
const IGNORED = /^(?:STYLE|SCRIPT|TEMPLATE|NOSCRIPT|TITLE)$/;
const ATOM = /^(?:IMG|VIDEO|AUDIO|CANVAS|SVG|OBJECT|EMBED|IFRAME|BUTTON|SELECT|TEXTAREA|INPUT|MATH)$/i;
/** Stands for an inline image, emoji or mention, so the words around it are not glued together. */
const ATOM_TEXT = "\uFFFC";
const ZERO_WIDTH_ONLY = /^[\u200B\u2060\uFEFF]*$/;

/** Not content: styles, and helpers that editors put next to the text. */
const isIgnored = (element: Element): boolean =>
  IGNORED.test(element.tagName) || element.matches("[data-slate-placeholder], .ProseMirror-separator");

/** Longer content than this is left alone rather than re-read on every keystroke. */
export const MAX_LENGTH = 200_000;

interface Segment {
  node: Text;
  from: number;
  to: number;
  protected: boolean;
}

export interface Point {
  node: Node;
  offset: number;
}

/**
 * The content of a rich editor as plain text, with a map back to DOM positions. Blocks and line breaks become
 * "\n". Every character of a text node maps to exactly one character here, so offsets inside a node need no
 * translation. The result depends only on the DOM, never on the selection.
 */
export class RichModel {
  text = "";
  private readonly segments: Segment[] = [];
  private readonly byNode = new Map<Node, Segment>();
  /** Text position just before each visited node, and at the end of each visited element. */
  private readonly before = new Map<Node, number>();
  private readonly end = new Map<Node, number>();
  /** Lines without a text node, where the caret sits in the element itself. */
  private readonly emptyLines = new Map<number, Point>();
  private pendingBreak = false;
  private lineStart = true;

  constructor(
    private readonly host: HTMLElement,
    /** False if the editor shows newlines and spaces as they are, as `white-space: pre-wrap` does. */
    private readonly collapses: boolean,
  ) {
    this.children(host, false);
  }

  get tooLong(): boolean {
    return this.text.length > MAX_LENGTH;
  }

  private children(parent: Element, isProtected: boolean): void {
    for (let node = parent.firstChild; node && !this.tooLong; node = node.nextSibling) {
      this.before.set(node, this.text.length);
      if (node.nodeType === Node.TEXT_NODE) this.addText(node as Text, isProtected);
      else if (node.nodeType === Node.ELEMENT_NODE) this.addElement(node as Element, isProtected);
    }
    this.end.set(parent, this.text.length);
  }

  private addText(node: Text, isProtected: boolean): void {
    const { data } = node;
    if (ZERO_WIDTH_ONLY.test(data) || this.isFormatting(data)) return;
    this.flushBreak();
    const segment = { node, from: this.text.length, to: this.text.length + data.length, protected: isProtected };
    this.segments.push(segment);
    this.byNode.set(node, segment);
    // Browsers and editors swap plain and non-breaking spaces while typing. That is not an edit.
    const text = data.replace(/\u00A0/g, " ");
    this.text += this.collapses ? text.replace(/[\n\r\t]/g, " ") : text.replace(/\r/g, " ");
    this.lineStart = false;
  }

  /** Indentation of the page's own markup between two tags. */
  private isFormatting(data: string): boolean {
    return this.collapses && /^[ \t\r]*\n\s*$/.test(data);
  }

  private addElement(element: Element, isProtected: boolean): void {
    if (isIgnored(element)) return;
    if (element.tagName === "BR") {
      this.flushBreak();
      this.before.set(element, this.text.length);
      if (this.lineStart) {
        const parent = element.parentNode!;
        this.emptyLines.set(this.text.length, { node: parent, offset: Array.from(parent.childNodes).indexOf(element) });
      }
      if (this.endsLine(element)) return;
      this.text += "\n";
      this.lineStart = true;
      return;
    }
    const block = BLOCK.test(element.tagName);
    if (block) this.startLine();
    if (ATOM.test(element.tagName) || element.getAttribute("contenteditable")?.toLowerCase() === "false") {
      this.flushBreak();
      this.text += ATOM_TEXT;
      this.lineStart = false;
    } else {
      const from = this.text.length;
      this.children(
        element,
        isProtected ||
          isCodeElement(element) ||
          element.getAttribute("spellcheck")?.toLowerCase() === "false" ||
          element.matches("a[href], [data-mention], [data-type='mention']"),
      );
      if (block && this.text.length === from && !this.emptyLines.has(from)) this.emptyLines.set(from, { node: element, offset: 0 });
    }
    if (block) this.pendingBreak = true;
  }

  private startLine(): void {
    if (this.pendingBreak || !this.lineStart) this.text += "\n";
    this.pendingBreak = false;
    this.lineStart = true;
  }

  private flushBreak(): void {
    if (this.pendingBreak) this.startLine();
  }

  /** A <br> with nothing after it on its line only props the line open. */
  private endsLine(br: Element): boolean {
    for (let node: Node = br; ; node = node.parentNode!) {
      for (let next = node.nextSibling; next; next = next.nextSibling) {
        if (next.nodeType === Node.TEXT_NODE) {
          const { data } = next as Text;
          if (!ZERO_WIDTH_ONLY.test(data) && !this.isFormatting(data)) return false;
        } else if (next.nodeType === Node.ELEMENT_NODE && !isIgnored(next as Element)) return BLOCK.test((next as Element).tagName);
      }
      const parent = node.parentNode;
      if (!parent || parent === this.host || BLOCK.test((parent as Element).tagName)) return true;
    }
  }

  /** Text position of a DOM position, or null if it is somewhere this model does not cover. */
  locate(node: Node, offset: number): number | null {
    if (node.nodeType === Node.TEXT_NODE) {
      const segment = this.byNode.get(node);
      return segment ? segment.from + Math.min(offset, segment.to - segment.from) : (this.before.get(node) ?? null);
    }
    for (let child = node.childNodes[offset] ?? null; child; child = child.nextSibling) {
      const at = this.before.get(child);
      if (at !== undefined) return at;
    }
    return this.end.get(node) ?? null;
  }

  /** Where to put the caret for a text position. */
  caret(at: number): Point | null {
    const empty = this.emptyLines.get(at);
    if (empty) return empty;
    const segment = this.segments.find((s) => s.from < at && at <= s.to) ?? this.segments.find((s) => s.from === at);
    return segment ? { node: segment.node, offset: at - segment.from } : null;
  }

  range(from: number, to: number): Range | null {
    const start = this.segments.find((s) => s.from <= from && from < s.to);
    const end = this.segments.find((s) => s.from < to && to <= s.to);
    if (!start || !end) return null;
    const range = this.host.ownerDocument.createRange();
    range.setStart(start.node, from - start.from);
    range.setEnd(end.node, to - end.from);
    return range;
  }

  isProtected(from: number, to: number): boolean {
    return this.segments.some((s) => s.protected && s.from < to && s.to > from);
  }
}
