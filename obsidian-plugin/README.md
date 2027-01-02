# FlowFix for Obsidian

Fixes typos and wrong words as you type, using the FlowFix daemon on your own computer. Desktop only, Obsidian 1.13 or later.

## Install

```sh
npm install
npm run build
```

Copy `main.js`, `manifest.json` and `styles.css` to `<vault>/.obsidian/plugins/flowfix/`, then turn on FlowFix under
**Settings → Community plugins**. Start the daemon first or later; the plugin connects by itself.

## Use

- Finish a word with Space or punctuation and it is checked. Up to three earlier words are checked again as you go on.
- Press **Backspace** right after a fix to get your word back. FlowFix will not change it again. Once you have typed another word, Backspace only deletes.
- Turn off **Learn from my edits** in the settings to stop FlowFix from remembering what you undo or retype. Backspace still takes a fix back.
- **Forget everything** clears what was learned, in the plugin and in the daemon. The ✕ next to a word does it for that word.
- **Ctrl/Cmd+Z**, the **Undo last fix** command, and hovering over a fixed word also undo.
- The status bar shows the connection, model, latency and number of fixes. Click it to turn FlowFix on or off.

**Settings → FlowFix → Model size** switches between Small, Medium (the default) and Large. **Switch model** downloads the size
you picked if needed and deletes the other models.

**Settings → FlowFix → Updates** shows the plugin and the model separately, and updating one never touches the other. New versions of
the plugin install by themselves; new models wait for **Update model** unless you turn on **Auto-update models**. FlowFix looks for
updates when it connects to the daemon and every 6 hours, and installs a release by itself only once. **Daemon** shows the
daemon's version; it updates itself.

It never changes code, math, frontmatter, links, tags, HTML, numbers, full names, pasted text, or text you typed earlier.

## Develop

| Command | |
|---|---|
| `npm run dev` | Rebuild on change |
| `npm test` | Unit and integration tests |
| `npm run typecheck` | Types only |

| File | Role |
|---|---|
| `src/editor.ts` | CodeMirror extension: triggers, applying fixes, undo |
| `src/markdown.ts`, `src/words.ts` | What must not be touched |
| `src/window.ts` | What is sent to the daemon |
| `src/typing.ts` | Tracks what was just typed; learns from Backspace |
| `src/fixes.ts` | Applied fixes, highlights and document versions |
| `src/models.ts` | Choosing a model size and following the switch. Also used by the Chrome extension |
| `src/updates.ts` | Finding and installing updates, one channel each for UI and models. Also used by the Chrome extension |
| `src/self-update.ts` | Replacing the plugin's own files and reloading it |
| `src/client.ts` | HTTP client with timeouts, backoff and an offline queue |

The daemon API is in [`../docs/protocol.md`](../docs/protocol.md).
