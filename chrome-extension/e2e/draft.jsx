// Draft.js predates React 19, so it gets its own bundle with React 18.
import { Editor, EditorState } from "draft-js";
import React, { useState } from "react";
import { createRoot } from "react-dom/client";

function App() {
  const [state, setState] = useState(() => EditorState.createEmpty());
  window.model = () => state.getCurrentContent().getPlainText("\n");
  return <Editor editorState={state} onChange={setState} spellCheck />;
}
createRoot(document.getElementById("root")).render(<App />);
setTimeout(() => (document.querySelector("[contenteditable]").id = "editor"), 100);
