// Mounts one real editor per page, chosen by ?editor=. `window.model()` returns the text the editor itself believes in.
import { createEmptyHistoryState, registerHistory } from "@lexical/history";
import { registerRichText } from "@lexical/rich-text";
import { $getRoot, createEditor } from "lexical";
import { baseKeymap } from "prosemirror-commands";
import { history, redo, undo } from "prosemirror-history";
import { keymap } from "prosemirror-keymap";
import { schema } from "prosemirror-schema-basic";
import { EditorState } from "prosemirror-state";
import { EditorView } from "prosemirror-view";
import Quill from "quill";
import React, { useState } from "react";
import { createRoot } from "react-dom/client";
import { createEditor as createSlate, Editor, Node } from "slate";
import { withHistory } from "slate-history";
import { Editable, Slate, withReact } from "slate-react";

const root = document.getElementById("root");
const div = (attributes = {}) => {
  const el = Object.assign(document.createElement("div"), { id: "editor" });
  for (const [name, value] of Object.entries(attributes)) el.setAttribute(name, value);
  root.append(el);
  return el;
};

/** innerText reports an empty last line as two newlines. */
const innerText = (el) => el.innerText.replace(/\u00a0/g, " ").replace(/\n\n$/, "\n");

const editors = {
  textarea() {
    root.innerHTML = '<textarea id="editor" rows="4"></textarea>';
    const el = document.getElementById("editor");
    window.model = () => el.value;
  },
  input() {
    root.innerHTML = '<input id="editor" name="subject">';
    const el = document.getElementById("editor");
    window.model = () => el.value;
  },
  shadow() {
    const host = document.createElement("section");
    root.append(host);
    host.attachShadow({ mode: "open" }).innerHTML = '<div id="editor" contenteditable></div>';
    const el = host.shadowRoot.getElementById("editor");
    el.style.minHeight = "40px";
    window.model = () => innerText(el);
    window.editorElement = () => el;
  },
  react() {
    function App() {
      const [value, setValue] = useState("");
      window.model = () => value;
      return <textarea id="editor" value={value} onChange={(e) => setValue(e.target.value)} />;
    }
    createRoot(root).render(<App />);
  },
  plain() {
    const el = div({ contenteditable: "true" });
    window.model = () => innerText(el);
  },
  lexical() {
    const el = div({ contenteditable: "true" });
    const editor = createEditor({ namespace: "e2e", onError: (e) => console.error(e) });
    editor.setRootElement(el);
    registerRichText(editor);
    registerHistory(editor, createEmptyHistoryState(), 300);
    window.model = () => editor.getEditorState().read(() => $getRoot().getTextContent().replace(/\n\n/g, "\n"));
  },
  prosemirror() {
    const view = new EditorView(div(), {
      state: EditorState.create({
        schema,
        plugins: [history(), keymap({ "Mod-z": undo, "Mod-y": redo }), keymap(baseKeymap)],
      }),
    });
    view.dom.id = "editor";
    view.dom.parentElement.id = "";
    view.dom.style.whiteSpace = "pre-wrap";
    window.model = () => view.state.doc.textBetween(0, view.state.doc.content.size, "\n");
  },
  slate() {
    const editor = withHistory(withReact(createSlate()));
    window.model = () => editor.children.map((n) => Node.string(n)).join("\n");
    const onKeyDown = (e) => {
      if (e.ctrlKey && e.key === "z") {
        e.preventDefault();
        editor.undo();
      }
    };
    createRoot(root).render(
      <Slate editor={editor} initialValue={[{ type: "paragraph", children: [{ text: "" }] }]}>
        <Editable id="editor" placeholder="Message #general" onKeyDown={onKeyDown} />
      </Slate>,
    );
    window.slate = { editor, Editor };
  },
  quill() {
    const quill = new Quill(div());
    quill.root.parentElement.id = "";
    quill.root.id = "editor";
    // From Quill's own stylesheet, which this page does not load.
    quill.root.style.whiteSpace = "pre-wrap";
    window.model = () => quill.getText().replace(/\n$/, "");
  },
};

editors[new URLSearchParams(location.search).get("editor")]?.();
