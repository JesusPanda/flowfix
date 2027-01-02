import { isolateHistory } from "@codemirror/commands";
import { syntaxTree } from "@codemirror/language";
import { Prec, Transaction, type EditorState, type Extension } from "@codemirror/state";
import { EditorView, hoverTooltip, keymap, ViewPlugin, type ViewUpdate } from "@codemirror/view";
import type { FlowFixSettings } from "./config";
import { addFixes, docVersion, fixField, fixState, ownChange, removeFix, stopHighlight, type Fix } from "./fixes";
import { inlineProtectedRanges, lineContext, overlaps, type Range } from "./markdown";
import type { Memory } from "./memory";
import {
  errorTypeOf,
  type BatchRequest,
  type BatchResponse,
  type CorrectRequest,
  type CorrectResponse,
  type Decision,
  type Feedback,
} from "./protocol";
import { BackspaceLearner, isLearnable, TypingRun } from "./typing";
import { extractSingle, extractTrailing, type GuardOptions, type Target } from "./window";
import { hasWord, isWordChar } from "./words";

export interface Daemon {
  readonly available: boolean;
  /** Resolve to null on any failure. Must never reject. */
  correct(request: CorrectRequest): Promise<CorrectResponse | null>;
  correctBatch(request: BatchRequest): Promise<BatchResponse | null>;
  feedback(item: Feedback): void;
}

export interface FlowFixHost {
  readonly settings: FlowFixSettings;
  readonly memory: Memory;
  readonly daemon: Daemon;
  onFixed(count: number): void;
  /** `newWord` is true when the word joined the rejected list and should be saved. */
  onRejected(typed: string, newWord: boolean): void;
}

export const HIGHLIGHT_MS = 2500;
/** After a pause, retry words whose earlier answer arrived too late to use. */
export const IDLE_RETRY_MS = 400;
/** A Backspace this soon after a fix was already on its way and is meant for the text. */
export const REACTION_MS = 100;
/** How long Backspace keeps meaning "undo that fix". */
export const UNDO_WINDOW_MS = 8000;

/** `.` and `:` are left out: "example." may be the start of "example.com". The next space covers them. */
const BOUNDARY = /^[\s,;!?)"”]$/u;
const PROTECTED_NODE =
  /(?:^|[_-])(?:inline-code|codeblock|math|url|internal-link|hashtag|frontmatter|link|comment|blockid|footref|embed)(?:$|[_-])/;

type Outcome = "none" | "answered" | "dropped";

class FlowFixView {
  private readonly run = new TypingRun();
  private readonly learner = new BackspaceLearner();
  /** Words the user explicitly kept (rejected FlowFix fixes or confirmed valid retyped words). */
  private settled: Range[] = [];
  /** Words the user backspaced and retyped: still fix if misspelled, leave alone if valid. */
  private retyped: Range[] = [];
  /** The fix that Backspace would undo right now. Only ever the word right before the cursor. */
  private armed: number | null = null;
  private armedAt = 0;
  private nextFixId = 1;
  private generation = 0;
  private needsRetry = false;
  private lastAnswered: Target | null = null;
  private checkTimer = 0;
  private idleTimer = 0;
  private highlightTimers = new Set<number>();
  private destroyed = false;

  constructor(
    private readonly view: EditorView,
    private readonly host: FlowFixHost,
  ) {}

  destroy(): void {
    this.destroyed = true;
    window.clearTimeout(this.checkTimer);
    window.clearTimeout(this.idleTimer);
    for (const timer of this.highlightTimers) window.clearTimeout(timer);
  }

  // ---- Watching the document. Runs on every keystroke, so it only does bookkeeping. ----

  update(update: ViewUpdate): void {
    for (const tr of update.transactions) {
      if (tr.docChanged) this.onDocChange(tr);
      else if (tr.selection) this.onSelection(tr);
    }
  }

  private onSelection(tr: Transaction): void {
    const { main } = tr.newSelection;
    if (tr.newSelection.eq(tr.startState.selection)) return;
    this.armed = null;
    if (!main.empty || tr.newSelection.ranges.length > 1 || main.head !== this.run.to) {
      this.run.reset();
      this.learner.cancel();
    }
  }

  private onDocChange(tr: Transaction): void {
    const changes: { from: number; to: number; at: number; text: string }[] = [];
    tr.changes.iterChanges((from, to, at, _end, text) => changes.push({ from, to, at, text: text.toString() }), true);

    this.settled = this.settled
      .map((r) => ({ from: tr.changes.mapPos(r.from, 1), to: tr.changes.mapPos(r.to, -1) }))
      .filter((r) => r.to > r.from);
    this.retyped = this.retyped
      .map((r) => ({ from: tr.changes.mapPos(r.from, 1), to: tr.changes.mapPos(r.to, -1) }))
      .filter((r) => r.to > r.from);
    if (this.lastAnswered) {
      const { from, to } = this.lastAnswered;
      this.lastAnswered = { ...this.lastAnswered, from: tr.changes.mapPos(from, 1), to: tr.changes.mapPos(to, -1) };
    }

    if (tr.annotation(ownChange)) {
      // `at` already includes the shift from earlier changes in this transaction.
      for (const c of changes) this.run.replaceOwn(c.at, c.at + (c.to - c.from), c.text.length);
      return;
    }
    this.armed = null;

    if (tr.isUserEvent("undo") || tr.isUserEvent("redo")) {
      if (tr.isUserEvent("undo")) this.detectUndoneFixes(tr);
      this.run.reset();
      this.learner.cancel();
      return;
    }

    const change = changes.length === 1 && tr.newSelection.ranges.length === 1 ? changes[0]! : null;
    const event = tr.annotation(Transaction.userEvent) ?? "";
    // Obsidian's own Enter handling does not always label the change as typing.
    const enter = !!change && change.from === this.run.to && /^\n[\s>\-*+\d.)[\]xX]*$/.test(change.text);
    const typed = event === "input" || event.startsWith("input.type") || (enter && !event.startsWith("input.paste"));

    if (change && typed && change.text) this.onTyped(tr, change, event.startsWith("input.type.compose"));
    else if (change && !change.text && tr.isUserEvent("delete")) this.onDeleted(tr, change);
    else this.onForeignChange(tr);
  }

  private onTyped(
    tr: Transaction,
    change: { from: number; to: number; text: string },
    composing: boolean,
  ): void {
    const { from, to, text } = change;
    const overwritten = tr.startState.doc.sliceString(from, to);
    const line = tr.newDoc.lineAt(from);
    // Typing a closing bracket over the auto-inserted one replaces it with itself.
    const replaced = overwritten !== "" && overwritten !== text;
    this.run.insert(from, text, performance.now(), line.text.slice(from + text.length - line.from), replaced);
    if (replaced) this.learner.cancel();

    if (!isWordChar(text[0])) {
      const pair = this.learner.onBoundary(tr.newDoc, from);
      if (pair) this.onRetyped(tr.newDoc, pair);
    }
    this.scheduleIdle();
    if (composing || this.view.composing || this.view.compositionStarted) return;
    if (text.startsWith("\n")) this.scheduleCheck(from);
    else if (BOUNDARY.test(text) && !/\s/.test(tr.newDoc.sliceString(from - 1, from))) this.scheduleCheck(null);
  }

  private onDeleted(tr: Transaction, change: { from: number; to: number }): void {
    if (tr.isUserEvent("delete.backward")) {
      const { doc } = tr.startState;
      this.learner.onDelete(doc, change.from, change.to, (a, b) => this.run.wasTyped(a, b));
    } else this.learner.cancel();
    this.run.delete(change.from, change.to, tr.newDoc);
  }

  /** Paste, sync, another plugin, list renumbering. Harmless unless it touches what the user is typing. */
  private onForeignChange(tr: Transaction): void {
    this.learner.cancel();
    if (!this.run.active) return;
    if (tr.changes.touchesRange(this.run.from, this.run.to)) this.run.reset();
    else {
      const shift = tr.changes.mapPos(this.run.from, 1) - this.run.from;
      this.run.from += shift;
      this.run.to += shift;
    }
  }

  private onRetyped(
    doc: EditorState["doc"],
    pair: { before: string; after: string; complete: boolean; from: number; to: number },
  ): void {
    // Allow non-word fixes if the retyped word is still misspelled, but never swap a valid real word.
    this.markRetyped(pair);
    const { enabled, learnFromEdits } = this.host.settings;
    if (!enabled || !learnFromEdits || !isLearnable(pair.before, pair.after)) return;
    const line = doc.lineAt(pair.from);
    const inline = inlineProtectedRanges(line.text);
    if (lineContext(doc, line.number).protected || overlaps(inline, pair.from - line.from, pair.to - line.from)) return;
    this.host.daemon.feedback({
      typed_before_backspace: pair.before,
      typed_after_backspace: pair.after,
      typed_before_complete: pair.complete,
    });
  }

  private detectUndoneFixes(tr: Transaction): void {
    for (const fix of tr.startState.field(fixField)) {
      const from = tr.changes.mapPos(fix.from, -1);
      const to = tr.changes.mapPos(fix.to, 1);
      if (tr.newDoc.sliceString(from, to) === fix.original) this.reject(fix, { from, to });
    }
  }

  private settle(range: Range): void {
    this.settled.push({ from: range.from, to: range.to });
    if (this.settled.length > 200) this.settled.shift();
  }

  private markRetyped(range: Range): void {
    this.retyped.push({ from: range.from, to: range.to });
    if (this.retyped.length > 200) this.retyped.shift();
  }

  // ---- Asking the daemon. Always off the keystroke path. ----

  private scheduleCheck(lineEnd: number | null): void {
    window.clearTimeout(this.checkTimer);
    this.checkTimer = window.setTimeout(() => void this.check(lineEnd), 0);
  }

  private scheduleIdle(): void {
    window.clearTimeout(this.idleTimer);
    this.idleTimer = window.setTimeout(() => {
      if (!this.needsRetry) return;
      this.needsRetry = false;
      this.generation++;
      const catchup = Math.min(8, this.host.settings.delayedWords + 5);
      void this.checkTrailing(this.view.state.selection.main.head, catchup, 0, "delayed");
    }, IDLE_RETRY_MS);
  }

  private canCheck(): boolean {
    const { settings, daemon } = this.host;
    const { state } = this.view;
    return (
      !this.destroyed &&
      settings.enabled &&
      (settings.fixNonWords || settings.fixRealWords) &&
      daemon.available &&
      !state.readOnly &&
      !this.view.composing &&
      state.selection.ranges.length === 1 &&
      state.selection.main.empty
    );
  }

  private guardOptions(): GuardOptions {
    const { settings, memory } = this.host;
    const { state } = this.view;
    return {
      protectProperNames: settings.protectProperNames,
      fixObviousNameTypos: settings.fixObviousNameTypos,
      isBlocked: (word) =>
        this.run.coverage(word.from, word.to, state.doc) === "none" ||
        overlaps(this.settled, word.from, word.to) ||
        // Never re-judge our own output, or two passes could flip a word back and forth.
        state.field(fixField).some((f) => f.from < word.to && f.to > word.from) ||
        memory.blocksWord(word.text) ||
        inProtectedNode(state, word.from),
      isNonWordOnly: (word) =>
        this.run.coverage(word.from, word.to, state.doc) === "non-word-only" ||
        overlaps(this.retyped, word.from, word.to),
    };
  }

  private async check(lineEnd: number | null): Promise<void> {
    if (!this.canCheck()) return;
    const generation = ++this.generation;
    const { delayedWords, fixRealWords } = this.host.settings;
    if (lineEnd !== null) {
      await this.checkTrailing(lineEnd, delayedWords + 1, 0, "paragraph");
      return;
    }
    const outcome = await this.checkFinished();
    // A newer check has started and covers these words itself.
    if (generation !== this.generation || !this.canCheck()) return;
    const missed = outcome === "dropped" ? 1 : 0;
    const count = (fixRealWords ? delayedWords : 0) + missed;
    await this.checkTrailing(this.view.state.selection.main.head, count, 1 - missed, "delayed");
  }

  /** The word that was just finished. */
  private async checkFinished(): Promise<Outcome> {
    const { state } = this.view;
    const cursor = state.selection.main.head;
    const single = extractSingle(state.doc, cursor, this.guardOptions());
    if (!single) return "none";
    const { target } = single;
    // "teh," was checked at the comma. Do not ask again at the space.
    if (this.lastAnswered?.from === target.from && this.lastAnswered.text === target.text) return "answered";
    const version = docVersion(state);
    const reply = await this.host.daemon.correct({
      doc_version: version,
      text_before: single.textBefore,
      target_word: target.text,
      text_after: single.textAfter,
      cursor_offset: cursor,
      mode: "space",
      keystroke_ms: this.run.keystrokes(target.from, target.to),
    });
    if (!reply || !this.isCurrent(version, reply.doc_version)) {
      this.needsRetry = true;
      return "dropped";
    }
    this.lastAnswered = target;
    this.apply([{ target, decision: reply }]);
    return "answered";
  }

  /** Words behind the cursor, now that something follows them. */
  private async checkTrailing(cursor: number, count: number, skip: number, mode: "delayed" | "paragraph"): Promise<void> {
    if (!this.canCheck()) return;
    const { state } = this.view;
    const batch = extractTrailing(state.doc, cursor, count, skip, this.guardOptions(), mode === "paragraph");
    if (!batch) return;
    const version = docVersion(state);
    const reply = await this.host.daemon.correctBatch({
      doc_version: version,
      mode,
      text_before: batch.textBefore,
      words: batch.words,
      text_after: batch.textAfter,
      cursor_offset: state.selection.main.head,
    });
    if (!reply || !this.isCurrent(version, reply.doc_version)) {
      this.needsRetry = true;
      return;
    }
    this.needsRetry = false;
    const items: { target: Target; decision: Decision }[] = [];
    for (const result of reply.results) {
      const target = batch.targets[result.id];
      if (target && !items.some((i) => i.target === target)) items.push({ target, decision: result });
    }
    this.apply(items);
  }

  /** The one gate every asynchronous reply passes: if the document moved on at all, the reply is discarded. */
  private isCurrent(sent: number, echoed: number): boolean {
    return !this.destroyed && echoed === sent && docVersion(this.view.state) === sent;
  }

  // ---- Changing the document ----

  private apply(items: { target: Target; decision: Decision }[]): void {
    if (!this.canCheck()) return;
    const { state } = this.view;
    const { head } = state.selection.main;
    const evaluated = items.map(({ target, decision }) => ({ target, decision, text: this.accept(target, decision) }));
    // Once a retyped word is confirmed valid (no non-word fix), settle it so later delayed passes skip it.
    for (const { target, text } of evaluated) {
      if (target.soft === "retyped" && text === null) this.settle(target);
    }
    const accepted = evaluated
      .filter((i): i is typeof i & { text: string } => i.text !== null)
      .filter(({ target }) => state.doc.sliceString(target.from, target.to) === target.text)
      .filter(({ target }) => head < target.from || head > target.to)
      .sort((a, b) => a.target.from - b.target.from);
    if (!accepted.length) return;

    let shift = 0;
    const fixes = accepted.map(({ target, decision, text }): Fix => {
      const from = target.from + shift;
      shift += text.length - target.text.length;
      return {
        id: this.nextFixId++,
        from,
        to: from + text.length,
        original: target.text,
        replacement: text,
        errorType: errorTypeOf(decision),
        highlighted: this.host.settings.highlightFixes,
      };
    });
    this.view.dispatch({
      changes: accepted.map(({ target, text }) => ({ from: target.from, to: target.to, insert: text })),
      effects: addFixes.of(fixes),
      // Its own history step, so Ctrl+Z takes back the fix and not the sentence around it.
      annotations: [ownChange.of(true), isolateHistory.of("full"), Transaction.userEvent.of("flowfix.fix")],
    });
    // With another word typed since, Backspace is about that word, not about the fix before it.
    const last = fixes[fixes.length - 1]!;
    const { doc, selection } = this.view.state;
    const behind = selection.main.head >= last.to ? doc.sliceString(last.to, selection.main.head) : null;
    this.armed = behind !== null && !hasWord(behind) ? last.id : null;
    this.armedAt = performance.now();
    this.host.onFixed(fixes.length);
    if (this.host.settings.highlightFixes) this.fadeLater(fixes.map((f) => f.id));
  }

  /** The replacement text if this decision clears every bar the user has set, otherwise null. */
  private accept(target: Target, decision: Decision): string | null {
    const { settings, memory } = this.host;
    let text = decision.replacement;
    if (decision.action !== "replace" || typeof text !== "string" || !(decision.confidence <= 1)) return null;
    if (target.text.includes("’")) text = text.replace(/'/g, "’");
    if (text === target.text || !/^[\p{L}\p{M}'’]+(?:[ -][\p{L}\p{M}'’]+)*$/u.test(text)) return null;
    // A much longer or shorter word is a rewrite, not a typo fix.
    if (Math.abs(text.length - target.text.length) > 4) return null;

    const type = errorTypeOf(decision);
    if (type === "non_word" ? !settings.fixNonWords : !settings.fixRealWords) return null;
    if (target.soft && type !== "non_word") return null;
    const threshold = target.soft === "proper-name"
      ? settings.properNameThreshold
      : type === "non_word"
        ? settings.nonWordThreshold
        : settings.realWordThreshold;
    if (decision.confidence < threshold || memory.blocksPair(target.text, text)) return null;
    return text;
  }

  private fadeLater(ids: number[]): void {
    const timer = window.setTimeout(() => {
      this.highlightTimers.delete(timer);
      if (!this.destroyed) this.view.dispatch({ effects: stopHighlight.of(ids) });
    }, HIGHLIGHT_MS);
    this.highlightTimers.add(timer);
  }

  // ---- Undo ----

  /** Backspace right after a fix. Returns false to let the key do its normal job. */
  undoArmed(): boolean {
    const { state } = this.view;
    const { main } = state.selection;
    const age = performance.now() - this.armedAt;
    if (this.armed === null || !main.empty || age < REACTION_MS || age > UNDO_WINDOW_MS) return false;
    const fix = state.field(fixField).find((f) => f.id === this.armed);
    if (!fix) return false;
    this.revert(fix);
    return true;
  }

  undoLast(): boolean {
    const fix = this.view.state.field(fixField).reduce<Fix | null>((a, b) => (a && a.id > b.id ? a : b), null);
    if (fix) this.revert(fix);
    return fix !== null;
  }

  revert(fix: Fix): void {
    if (this.armed === fix.id) this.armed = null;
    this.view.dispatch({
      changes: { from: fix.from, to: fix.to, insert: fix.original },
      effects: removeFix.of(fix.id),
      annotations: [ownChange.of(true), isolateHistory.of("full"), Transaction.userEvent.of("flowfix.revert")],
    });
    this.reject(fix, { from: fix.from, to: fix.from + fix.original.length });
  }

  private reject(fix: Fix, range: Range): void {
    this.settle(range);
    if (!this.host.settings.learnFromEdits) {
      this.host.onRejected(fix.original, false);
      return;
    }
    const isNew = this.host.memory.reject(fix.original, fix.replacement, fix.errorType);
    this.host.onRejected(fix.original, isNew);
    this.host.daemon.feedback({
      typed: fix.original,
      suggested: fix.replacement,
      accepted: false,
      error_type: fix.errorType,
    });
  }
}

/** Second opinion from Obsidian's own parser, on top of the text-based guards. */
function inProtectedNode(state: EditorState, pos: number): boolean {
  for (let node = syntaxTree(state).resolveInner(pos, 1); ; node = node.parent) {
    if (PROTECTED_NODE.test(node.name)) return true;
    if (!node.parent) return false;
  }
}

export interface FlowFixEditor {
  extension: Extension;
  undoLast(view: EditorView): boolean;
}

export function createFlowFixEditor(host: FlowFixHost): FlowFixEditor {
  const plugin = ViewPlugin.define((view) => new FlowFixView(view, host));
  const tooltip = hoverTooltip((view, pos) => {
    const fix = view.state.field(fixField).find((f) => f.from <= pos && f.to >= pos);
    if (!fix) return null;
    return {
      pos: fix.from,
      end: fix.to,
      above: true,
      create: () => {
        const doc = view.dom.ownerDocument;
        const dom = doc.createElement("div");
        dom.className = "flowfix-tooltip";
        const label = doc.createElement("span");
        label.textContent = `You typed “${fix.original}”`;
        const button = doc.createElement("button");
        button.textContent = "Undo";
        button.addEventListener("click", () => {
          // The tooltip can outlive edits elsewhere, so look the fix up again.
          const current = view.state.field(fixField).find((f) => f.id === fix.id);
          if (current) view.plugin(plugin)?.revert(current);
          view.focus();
        });
        dom.append(label, button);
        return { dom };
      },
    };
  });
  return {
    extension: [
      fixState,
      plugin,
      tooltip,
      Prec.highest(keymap.of([{ key: "Backspace", run: (view) => view.plugin(plugin)?.undoArmed() ?? false }])),
    ],
    undoLast: (view) => view.plugin(plugin)?.undoLast() ?? false,
  };
}
