/** jsdom has no editing engine. These stand in for what Chrome does, and nothing more. */
import { afterEach, vi } from "vitest";
import { DEFAULT_SETTINGS, type Settings } from "../src/config";
import { Controller } from "../src/controller";
import type { Daemon, Fix, Host } from "../src/session";
import { Memory, type BatchRequest, type BatchResponse, type CorrectRequest, type CorrectResponse, type Decision, type Feedback } from "../src/shared";

type Control = HTMLInputElement | HTMLTextAreaElement;
const isControl = (el: Element | null): el is Control => el?.tagName === "TEXTAREA" || el?.tagName === "INPUT";

const inputEvent = (type: string, inputType: string, data: string | null): InputEvent =>
  new InputEvent(type, { inputType, data, bubbles: true, cancelable: type === "beforeinput", composed: true });

/** Replace the current selection, as typing and execCommand both do. */
function insertAtSelection(text: string): void {
  const active = document.activeElement;
  if (isControl(active)) {
    active.setRangeText(text, active.selectionStart!, active.selectionEnd!, "end");
    return;
  }
  const selection = document.getSelection()!;
  const range = selection.getRangeAt(0);
  range.deleteContents();
  let node = range.startContainer;
  let offset = range.startOffset;
  if (!(node instanceof Text)) {
    const created = document.createTextNode("");
    node.insertBefore(created, node.childNodes[offset] ?? null);
    created.parentElement!.querySelectorAll(":scope > br").forEach((br) => br.remove());
    [node, offset] = [created, 0];
  }
  (node as Text).insertData(offset, text);
  selection.collapse(node, offset + text.length);
}

document.execCommand = (command: string, _ui?: boolean, value?: string): boolean => {
  if (command !== "insertText") return false;
  insertAtSelection(value ?? "");
  (document.activeElement ?? document.body).dispatchEvent(inputEvent("input", "insertText", value ?? ""));
  return true;
};
globalThis.StaticRange ??= class {
  constructor(init: StaticRangeInit) {
    Object.assign(this, init);
  }
} as unknown as typeof StaticRange;

function key(el: Element, init: KeyboardEventInit): boolean {
  return el.dispatchEvent(new KeyboardEvent("keydown", { bubbles: true, cancelable: true, composed: true, ...init }));
}
const target = (): Element => document.activeElement ?? document.body;

export function typeKey(ch: string): void {
  const el = target();
  if (!key(el, { key: ch === "\n" ? "Enter" : ch })) return;
  const type = ch === "\n" ? "insertLineBreak" : "insertText";
  if (!el.dispatchEvent(inputEvent("beforeinput", type, ch))) return;
  insertAtSelection(ch);
  el.dispatchEvent(inputEvent("input", type, ch));
}
export async function type(text: string): Promise<void> {
  for (const ch of text) {
    typeKey(ch);
    await tick(30);
  }
}
/** Returns false if the key was taken over by FlowFix. */
export function backspace(): boolean {
  const el = target();
  if (!key(el, { key: "Backspace" })) return false;
  el.dispatchEvent(inputEvent("beforeinput", "deleteContentBackward", null));
  if (isControl(el)) {
    const at = el.selectionStart!;
    el.setRangeText("", at - 1, at, "end");
  } else {
    const { focusNode, focusOffset } = document.getSelection()!;
    (focusNode as Text).deleteData(focusOffset - 1, 1);
    document.getSelection()!.collapse(focusNode, focusOffset - 1);
  }
  el.dispatchEvent(inputEvent("input", "deleteContentBackward", null));
  return true;
}
export const tick = (ms = 0): Promise<unknown> => vi.advanceTimersByTimeAsync(ms);

export function decide(replacement: string, over: Partial<Decision> = {}): Decision {
  return { action: "replace", replacement, confidence: 0.99, error_type: "non_word", reason: "non_word:test", ...over };
}
const KEEP: Decision = { action: "keep", confidence: 1, reason: "known" };

export class FakeDaemon implements Daemon {
  available = true;
  delay = 1;
  /** Added to every echoed version, to imitate a reply for some other state of the text. */
  versionSkew = 0;
  single: Record<string, Decision> = { teh: decide("the") };
  batch: Record<string, Decision> = {};
  readonly requests: CorrectRequest[] = [];
  readonly batches: BatchRequest[] = [];
  readonly sent: Feedback[] = [];

  async correct(request: CorrectRequest): Promise<CorrectResponse | null> {
    this.requests.push(request);
    await wait(this.delay);
    return { ...(this.single[request.target_word] ?? KEEP), doc_version: request.doc_version + this.versionSkew, latency_ms: 1 };
  }
  async correctBatch(request: BatchRequest): Promise<BatchResponse | null> {
    this.batches.push(request);
    await wait(this.delay);
    const results = request.words.map(({ id, word }) => ({ id, ...(this.batch[word] ?? KEEP) }));
    return { doc_version: request.doc_version + this.versionSkew, latency_ms: 1, results };
  }
  feedback(item: Feedback): void {
    this.sent.push(item);
  }
}
const wait = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms));

export interface Rig {
  daemon: FakeDaemon;
  settings: Settings;
  memory: Memory;
  fixed: Fix[];
  rejected: { typed: string; newWord: boolean }[];
  controller: Controller;
  site: { on: boolean };
}
let current: Rig | null = null;

/** Puts `html` on the page, starts FlowFix and focuses #f. */
export function mount(html: string, settings: Partial<Settings> = {}): Rig & { el: HTMLElement } {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "performance", "Date"] });
  current?.controller.destroy();
  document.body.innerHTML = html;
  const daemon = new FakeDaemon();
  const memory = new Memory();
  const site = { on: true };
  const fixed: Fix[] = [];
  const rejected: Rig["rejected"] = [];
  const all = { ...DEFAULT_SETTINGS, ...settings };
  const host: Host = {
    settings: all,
    memory,
    daemon,
    onFixed: (_field, fixes) => fixed.push(...fixes),
    onRejected: (_field, fix, newWord) => rejected.push({ typed: fix.original, newWord }),
  };
  const controller = new Controller(host, () => all.enabled && site.on, () => true);
  current = { daemon, settings: all, memory, fixed, rejected, controller, site };
  const el = document.getElementById("f")!;
  el.focus();
  if (!isControl(el)) document.getSelection()!.selectAllChildren(el), document.getSelection()!.collapseToEnd();
  return { ...current, el };
}

export const caretOf = (el: HTMLElement): number => (el as Control).selectionStart!;

afterEach(() => {
  current?.controller.destroy();
  current = null;
  document.body.innerHTML = "";
  vi.useRealTimers();
});
