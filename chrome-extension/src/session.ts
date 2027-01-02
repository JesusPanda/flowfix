import { diff, mapPos, type Change } from "./changes";
import type { Settings } from "./config";
import type { Edit, Field } from "./fields";
import {
  BackspaceLearner,
  errorTypeOf,
  extractSingle,
  extractTrailing,
  hasWord,
  inlineProtectedRanges,
  isLearnable,
  isWordChar,
  lineContext,
  overlaps,
  TypingRun,
  type BatchRequest,
  type BatchResponse,
  type CorrectRequest,
  type CorrectResponse,
  type Decision,
  type ErrorType,
  type Feedback,
  type GuardOptions,
  type LearnedPair,
  type Memory,
  type Range as TextRange,
  type Target,
} from "./shared";
import { Text } from "./text";

/** The timings and rules below match obsidian-plugin/src/editor.ts. */
export const IDLE_RETRY_MS = 400;
/** A Backspace this soon after a fix was already on its way and is meant for the text. */
export const REACTION_MS = 100;
/** How long Backspace keeps meaning "undo that fix". */
export const UNDO_WINDOW_MS = 8000;
const MAX_FIXES = 50;

/** `.` and `:` are left out: "example." may be the start of "example.com". The next space covers them. */
const BOUNDARY = /^[\s,;!?)"”]$/u;
const TYPED = /^insert(?:Text|CompositionText|FromComposition|LineBreak|Paragraph)$/;
const DELETED_BACKWARD = /^delete(?:Content|Word|SoftLine|HardLine)Backward$/;

export interface Daemon {
  /** False while the daemon is known to be unreachable. */
  readonly available: boolean;
  /** Resolve to null on any failure. Must never reject. */
  correct(request: CorrectRequest): Promise<CorrectResponse | null>;
  correctBatch(request: BatchRequest): Promise<BatchResponse | null>;
  feedback(item: Feedback): void;
}

export interface Fix {
  id: number;
  from: number;
  to: number;
  original: string;
  replacement: string;
  errorType: ErrorType;
}

export interface Host {
  readonly settings: Settings;
  readonly memory: Memory;
  readonly daemon: Daemon;
  onFixed(field: Field, fixes: Fix[]): void;
  /** `newWord` is true when the word joined the rejected list and should be saved. */
  onRejected(field: Field, fix: Fix, newWord: boolean): void;
}

/** What the browser said an upcoming change is about. */
export interface Intent {
  type: string;
  composing: boolean;
  /** A real key press led to it. Scripts on the page can also cause input events. */
  byUser: boolean;
}

type Outcome = "none" | "answered" | "dropped";

/** Shared by every field on the page and never reset, so a reply for one can never match the version of another. */
let lastVersion = 0;

/** Watches one field and corrects what is typed there. */
export class FieldSession {
  private doc = Text.empty;
  private cursor: number | null = null;
  private version = ++lastVersion;
  private intent: Intent | null = null;
  private intentAt = 0;
  private composing = false;
  private focused = false;
  /** One of our own replacements is under way. */
  private busy = false;

  private readonly run = new TypingRun();
  private readonly learner = new BackspaceLearner();
  /** Words the user explicitly kept (rejected FlowFix fixes or confirmed valid retyped words). */
  private settled: TextRange[] = [];
  /** Words the user backspaced and retyped: still fix if misspelled, leave alone if valid. */
  private retyped: TextRange[] = [];
  private fixes: Fix[] = [];
  /** The fix that Backspace would undo right now. Only ever the word right before the cursor. */
  private armed: number | null = null;
  private armedAt = 0;
  private nextFixId = 1;
  private generation = 0;
  private needsRetry = false;
  private lastAnswered: Target | null = null;
  private checkTimer: ReturnType<typeof setTimeout> | undefined;
  private idleTimer: ReturnType<typeof setTimeout> | undefined;

  constructor(
    readonly field: Field,
    private readonly host: Host,
  ) {
    field.onMutate = () => this.sync();
  }

  focus(): void {
    if (this.focused) return;
    this.focused = true;
    this.field.focus();
    this.intent = null;
    this.sync();
    this.moveCursor(this.field.read().cursor);
  }

  blur(): void {
    this.focused = this.composing = false;
    this.armed = null;
    this.intent = null;
    this.run.reset();
    this.learner.cancel();
    this.field.blur();
    clearTimeout(this.checkTimer);
    clearTimeout(this.idleTimer);
  }

  // ---- Watching the text. Runs on every keystroke, so it only does bookkeeping. ----

  /** Call when a change is announced, before it happens. */
  expect(intent: Intent): void {
    if (this.busy) return;
    this.sync();
    this.intent = intent;
    this.intentAt = performance.now();
  }

  /** Call when an input event reports that a change has happened. */
  changed(intent: Intent): void {
    if (this.busy) return;
    // Undo often comes without a `beforeinput`, and an older announcement would be wrong for it.
    if (!this.intent || intent.type.startsWith("history")) this.expectNow(intent);
    this.sync();
    this.intent = null;
  }

  private expectNow(intent: Intent): void {
    this.intent = intent;
    this.intentAt = performance.now();
  }

  setComposing(composing: boolean): void {
    this.composing = composing;
  }

  selectionChanged(): void {
    if (this.busy || !this.focused) return;
    this.sync();
    const { cursor } = this.field.read();
    if (cursor !== this.cursor) this.moveCursor(cursor);
  }

  private moveCursor(cursor: number | null): void {
    this.cursor = cursor;
    this.armed = null;
    if (cursor === null || cursor !== this.run.to) {
      this.run.reset();
      this.learner.cancel();
    }
  }

  /** Compare the field with what we last saw. Frameworks change it in too many ways to rely on events alone. */
  private sync(): void {
    if (this.busy || !this.focused) return;
    const { text, cursor } = this.field.read();
    const intent = this.intent && performance.now() - this.intentAt < 500 ? this.intent : null;
    // Undo leaves the caret anywhere, so it says nothing about where the text changed.
    const change = diff(this.doc.toString(), text, intent?.type.startsWith("history") ? null : cursor);
    if (!change) return;
    const before = this.doc;
    this.intent = null;
    this.doc = new Text(text);
    this.cursor = cursor;
    this.version = ++lastVersion;
    this.onChange(before, change, intent);
  }

  private onChange(before: Text, change: Change, intent: Intent | null): void {
    const fixesBefore = this.fixes;
    this.follow(change);
    this.armed = null;

    if (intent?.type === "historyUndo" || intent?.type === "historyRedo") {
      if (intent.type === "historyUndo") this.detectUndoneFixes(fixesBefore, change);
      this.run.reset();
      this.learner.cancel();
    } else if (intent?.byUser && TYPED.test(intent.type) && change.text) this.onTyped(before, change, intent);
    else if (intent?.byUser && intent.type.startsWith("delete") && !change.text) {
      if (DELETED_BACKWARD.test(intent.type)) {
        const typed = (a: number, b: number): boolean => this.run.wasTyped(a, b);
        this.learner.onDelete(before, change.from, change.to, typed);
      } else this.learner.cancel();
      this.run.delete(change.from, change.to, this.doc);
    } else this.onForeignChange(change);
  }

  /** Keep every remembered position on its word. */
  private follow(change: Change): void {
    const moved = <T extends TextRange>(r: T): T => ({ ...r, from: mapPos(r.from, change, 1), to: mapPos(r.to, change, -1) });
    this.settled = this.settled.map(moved).filter((r) => r.to > r.from);
    this.retyped = this.retyped.map(moved).filter((r) => r.to > r.from);
    this.fixes = this.fixes
      .map(moved)
      // Once the user edits the word it is theirs, and there is nothing left to undo.
      .filter((f) => f.to > f.from && this.doc.sliceString(f.from, f.to) === f.replacement);
    if (this.lastAnswered) this.lastAnswered = moved(this.lastAnswered);
  }

  private onTyped(before: Text, change: Change, intent: Intent): void {
    const { from, to, text } = change;
    const line = this.doc.lineAt(from);
    const overwritten = before.sliceString(from, to);
    const replaced = overwritten !== "" && overwritten !== text;
    this.run.insert(from, text, performance.now(), line.text.slice(from + text.length - line.from), replaced);
    if (replaced) this.learner.cancel();

    if (!isWordChar(text[0])) {
      const pair = this.learner.onBoundary(this.doc, from);
      if (pair) this.onRetyped(pair);
    }
    this.scheduleIdle();
    if (intent.composing || this.composing) return;
    if (text.startsWith("\n")) this.scheduleCheck(from);
    else if (BOUNDARY.test(text) && !/\s/.test(this.doc.sliceString(from - 1, from))) this.scheduleCheck(null);
  }

  /** Paste, autofill, a script on the page. Harmless unless it touches what the user is typing. */
  private onForeignChange(change: Change): void {
    this.learner.cancel();
    if (!this.run.active) return;
    if (change.from <= this.run.to && change.to >= this.run.from) this.run.reset();
    else {
      const shift = mapPos(this.run.from, change, 1) - this.run.from;
      this.run.from += shift;
      this.run.to += shift;
    }
  }

  private onRetyped(pair: LearnedPair): void {
    // Allow non-word fixes if the retyped word is still misspelled, but never swap a valid real word.
    this.markRetyped(pair);
    const { enabled, learnFromEdits } = this.host.settings;
    if (!enabled || !learnFromEdits || !isLearnable(pair.before, pair.after)) return;
    const line = this.doc.lineAt(pair.from);
    const inline = inlineProtectedRanges(line.text);
    if (lineContext(this.doc, line.number).protected || overlaps(inline, pair.from - line.from, pair.to - line.from)) return;
    if (this.field.isProtected(pair.from, pair.to)) return;
    this.host.daemon.feedback({
      typed_before_backspace: pair.before,
      typed_after_backspace: pair.after,
      typed_before_complete: pair.complete,
    });
  }

  private detectUndoneFixes(fixes: Fix[], change: Change): void {
    for (const fix of fixes) {
      const from = mapPos(fix.from, change, -1);
      const to = mapPos(fix.to, change, 1);
      if (this.doc.sliceString(from, to) === fix.original) this.reject(fix, { from, to });
    }
  }

  private settle({ from, to }: TextRange): void {
    this.settled.push({ from, to });
    if (this.settled.length > 200) this.settled.shift();
  }

  private markRetyped({ from, to }: TextRange): void {
    this.retyped.push({ from, to });
    if (this.retyped.length > 200) this.retyped.shift();
  }

  // ---- Asking the daemon. Always off the keystroke path. ----

  private scheduleCheck(lineEnd: number | null): void {
    clearTimeout(this.checkTimer);
    this.checkTimer = setTimeout(() => void this.check(lineEnd), 0);
  }

  private scheduleIdle(): void {
    clearTimeout(this.idleTimer);
    this.idleTimer = setTimeout(() => {
      if (!this.needsRetry || !this.canCheck()) return;
      this.needsRetry = false;
      this.generation++;
      const catchup = Math.min(8, this.host.settings.delayedWords + 5);
      void this.checkTrailing(this.cursor!, catchup, 0, "delayed");
    }, IDLE_RETRY_MS);
  }

  private canCheck(): boolean {
    const { settings, daemon } = this.host;
    return (
      this.focused &&
      !this.busy &&
      !this.composing &&
      this.cursor !== null &&
      this.field.element.isConnected &&
      settings.enabled &&
      (settings.fixNonWords || settings.fixRealWords) &&
      daemon.available
    );
  }

  private guardOptions(): GuardOptions {
    const { settings, memory } = this.host;
    return {
      protectProperNames: settings.protectProperNames,
      fixObviousNameTypos: settings.fixObviousNameTypos,
      isBlocked: (word) =>
        this.run.coverage(word.from, word.to, this.doc) === "none" ||
        overlaps(this.settled, word.from, word.to) ||
        // Never re-judge our own output, or two passes could flip a word back and forth.
        overlaps(this.fixes, word.from, word.to) ||
        memory.blocksWord(word.text) ||
        this.field.isProtected(word.from, word.to),
      isNonWordOnly: (word) =>
        this.run.coverage(word.from, word.to, this.doc) === "non-word-only" ||
        overlaps(this.retyped, word.from, word.to),
    };
  }

  private async check(lineEnd: number | null): Promise<void> {
    this.sync();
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
    await this.checkTrailing(this.cursor!, (fixRealWords ? delayedWords : 0) + missed, 1 - missed, "delayed");
  }

  /** The word that was just finished. */
  private async checkFinished(): Promise<Outcome> {
    const cursor = this.cursor!;
    const single = extractSingle(this.doc, cursor, this.guardOptions());
    if (!single) return "none";
    const { target } = single;
    // "teh," was checked at the comma. Do not ask again at the space.
    if (this.lastAnswered?.from === target.from && this.lastAnswered.text === target.text) return "answered";
    const { version } = this;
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
    await this.apply([{ target, decision: reply }]);
    return "answered";
  }

  /** Words behind the cursor, now that something follows them. */
  private async checkTrailing(cursor: number, count: number, skip: number, mode: "delayed" | "paragraph"): Promise<void> {
    const batch = extractTrailing(this.doc, cursor, count, skip, this.guardOptions(), mode === "paragraph");
    if (!batch) return;
    const { version } = this;
    const reply = await this.host.daemon.correctBatch({
      doc_version: version,
      mode,
      text_before: batch.textBefore,
      words: batch.words,
      text_after: batch.textAfter,
      cursor_offset: this.cursor ?? cursor,
    });
    if (!reply || !this.isCurrent(version, reply.doc_version)) {
      this.needsRetry = true;
      return;
    }
    this.needsRetry = false;
    const items = new Map<Target, Decision>();
    for (const result of reply.results) {
      const target = batch.targets[result.id];
      if (target && !items.has(target)) items.set(target, result);
    }
    await this.apply(Array.from(items, ([target, decision]) => ({ target, decision })));
  }

  /** The one gate every asynchronous reply passes: if the text moved on at all, the reply is discarded. */
  private isCurrent(sent: number, echoed: number): boolean {
    this.sync();
    return this.focused && !this.busy && echoed === sent && this.version === sent;
  }

  // ---- Changing the text ----

  private async apply(items: { target: Target; decision: Decision }[]): Promise<void> {
    if (!this.canCheck()) return;
    // The browser reports caret moves late, so ask for the position rather than trust the last report.
    const { cursor } = this.field.read();
    if (cursor === null) return;
    const evaluated = items.map(({ target, decision }) => ({ target, decision, text: this.accept(target, decision) }));
    // Once a retyped word is confirmed valid (no non-word fix), settle it so later delayed passes skip it.
    for (const { target, text } of evaluated) {
      if (target.soft === "retyped" && text === null) this.settle(target);
    }
    const accepted = evaluated
      .filter((i): i is typeof i & { text: string } => i.text !== null)
      .filter(({ target }) => cursor < target.from || cursor > target.to)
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
      };
    });
    const edits = accepted.map(({ target, text }) => ({ from: target.from, to: target.to, text }));
    if (!(await this.edit(edits, cursor))) return;
    this.fixes = [...this.fixes, ...fixes].slice(-MAX_FIXES);
    // With another word typed since, Backspace is about that word, not about the fix before it.
    const last = fixes[fixes.length - 1]!;
    const caret = this.cursor ?? -1;
    this.armed = caret >= last.to && !hasWord(this.doc.sliceString(last.to, caret)) ? last.id : null;
    this.armedAt = performance.now();
    this.host.onFixed(this.field, fixes);
  }

  /** Make our own change and carry all bookkeeping across it. */
  private async edit(edits: Edit[], cursor: number): Promise<boolean> {
    const caret = edits.reduce((at, e) => (e.to <= cursor ? at + e.text.length - (e.to - e.from) : at), cursor);
    this.busy = true;
    let done = false;
    try {
      done = await this.field.replace(edits, caret);
    } catch {
      // The page tore the editor down under us. `sync` picks up whatever is left.
    } finally {
      this.busy = false;
    }
    if (!done) {
      this.sync();
      return false;
    }
    for (const edit of edits.toReversed()) {
      this.doc = new Text(this.doc.sliceString(0, edit.from) + edit.text + this.doc.sliceString(edit.to));
      this.follow(edit);
      this.run.replaceOwn(edit.from, edit.to, edit.text.length);
    }
    this.cursor = caret;
    this.version = ++lastVersion;
    return true;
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

  // ---- Undo ----

  /** Backspace right after a fix. Returns false to let the key do its normal job. */
  undoArmed(): boolean {
    // Keys pressed while a replacement settles would land on the wrong text.
    if (this.busy) return true;
    this.selectionChanged();
    const age = performance.now() - this.armedAt;
    if (this.armed === null || this.cursor === null || age < REACTION_MS || age > UNDO_WINDOW_MS) return false;
    const fix = this.fixes.find((f) => f.id === this.armed);
    if (!fix) return false;
    void this.revert(fix, this.cursor);
    return true;
  }

  private async revert(fix: Fix, cursor: number): Promise<void> {
    if (this.armed === fix.id) this.armed = null;
    if (!(await this.edit([{ from: fix.from, to: fix.to, text: fix.original }], cursor))) return;
    this.fixes = this.fixes.filter((f) => f.id !== fix.id);
    this.reject(fix, { from: fix.from, to: fix.from + fix.original.length });
  }

  private reject(fix: Fix, range: TextRange): void {
    this.settle(range);
    if (!this.host.settings.learnFromEdits) {
      this.host.onRejected(this.field, fix, false);
      return;
    }
    const isNew = this.host.memory.reject(fix.original, fix.replacement, fix.errorType);
    this.host.onRejected(this.field, fix, isNew);
    this.host.daemon.feedback({
      typed: fix.original,
      suggested: fix.replacement,
      accepted: false,
      error_type: fix.errorType,
    });
  }
}
