import { Annotation, StateEffect, StateField, type EditorState, type Extension } from "@codemirror/state";
import { Decoration, EditorView } from "@codemirror/view";
import type { ErrorType } from "./protocol";

export interface Fix {
  id: number;
  from: number;
  to: number;
  original: string;
  replacement: string;
  errorType: ErrorType;
  highlighted: boolean;
}

/** Marks transactions made by FlowFix itself. */
export const ownChange = Annotation.define<true>();

/** Positions refer to the document after the transaction that carries the effect. */
export const addFixes = StateEffect.define<Fix[]>();
export const removeFix = StateEffect.define<number>();
export const stopHighlight = StateEffect.define<number[]>();

const MAX_FIXES = 50;
const mark = Decoration.mark({ class: "flowfix-corrected" });

export const fixField = StateField.define<readonly Fix[]>({
  create: () => [],
  update(fixes, tr) {
    let next = fixes;
    if (tr.docChanged && next.length) {
      next = next
        .map((f) => ({ ...f, from: tr.changes.mapPos(f.from, 1), to: tr.changes.mapPos(f.to, -1) }))
        // Once the user edits the word it is theirs, and there is nothing left to undo.
        .filter((f) => f.to > f.from && tr.newDoc.sliceString(f.from, f.to) === f.replacement);
    }
    for (const effect of tr.effects) {
      if (effect.is(addFixes)) next = [...next, ...effect.value].slice(-MAX_FIXES);
      else if (effect.is(removeFix)) next = next.filter((f) => f.id !== effect.value);
      else if (effect.is(stopHighlight)) {
        next = next.map((f) => (effect.value.includes(f.id) ? { ...f, highlighted: false } : f));
      }
    }
    return next;
  },
  provide: (field) =>
    EditorView.decorations.from(field, (fixes) =>
      Decoration.set(fixes.filter((f) => f.highlighted).map((f) => mark.range(f.from, f.to)), true),
    ),
});

/**
 * Shared by every editor and never reset, so a reply for one note can never match the version of another.
 * Obsidian swaps the whole editor state when you switch notes, which would restart a per-state counter.
 */
let lastVersion = 0;

const versionField = StateField.define<number>({
  create: () => ++lastVersion,
  update: (version, tr) => (tr.docChanged ? ++lastVersion : version),
});

export const docVersion = (state: EditorState): number => state.field(versionField);
export const fixState: Extension = [versionField, fixField];
