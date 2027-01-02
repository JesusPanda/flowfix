# FlowFix for Chrome

Fixes typos and wrong words as you type in text fields on the web. The text goes to the FlowFix daemon on your own
computer and nowhere else.

## Load it

1. Build it:

   ```
   npm install
   npm run build
   ```

2. Open `chrome://extensions` and turn on **Developer mode**.
3. Click **Load unpacked** and choose `chrome-extension/dist`.
4. Start the daemon with `.\scripts\start-daemon.ps1`, then open the FlowFix popup. It should say **Online**.

After a new build, press the reload arrow on the FlowFix card in `chrome://extensions`.

## What it does

- **Space, comma or similar:** checks the word you finished, and the one to three words before it now that something follows them.
- **Backspace within 8 seconds of a fix:** takes the fix back and remembers it, unless you have typed another word since. **Ctrl+Z** works too, with the limits below.
- **Retyping a word by hand:** a likely typo repair is reported to the daemon so it can learn from it.
- **Learn from my undos and corrections:** turn this off in the popup and neither of the above is remembered. Backspace still takes a fix back.
- **Forget everything learned:** clears the words you kept and what the daemon learned. The × next to a word does it for that word.

**Model** in the popup switches between Small, Medium (the default) and Large. **Switch** downloads the size you picked if needed
and deletes the other models. The download goes on if you close the popup.

**Updates** in the popup shows the extension and the model separately, and updating one never touches the other. New versions of the
extension install by themselves; new models wait for **Update model** unless you turn on **Auto-update model**. FlowFix looks for
updates when it connects to the daemon and every 6 hours. **Daemon** shows the daemon's version; it updates itself.

The daemon puts the new files into the folder you loaded the extension from, wherever that is. It reads the location from FlowFix's own
entry in the profiles of Chrome, Edge, Brave, Chromium, Vivaldi and Arc. Keep that folder, and keep **Developer mode** on. If Chrome
does not have it, the files go to `chrome-extension/dist` next to the daemon, and the popup says so. The extension restarts only
once the new files are really there, and then keeps working in tabs that were already open. An install that failed is tried again later.

It never reads password, email, address, number, payment or one-time-code fields, code editors, terminals, or
anything with `spellcheck="false"`. In other fields it skips code, links, numbers, file names and full names.

## How it is built

| File | Job |
|---|---|
| `src/background.ts`, `router.ts`, `client.ts` | The service worker. The only part that contacts the daemon or writes settings |
| `src/content.ts`, `controller.ts` | Finds the field being typed in and routes page events to it |
| `src/eligibility.ts` | Which fields may be read at all |
| `src/session.ts` | One field: what was typed, what to ask, what to change, what to undo |
| `src/fields.ts`, `model.ts` | Reading and replacing text in form fields and rich editors |
| `src/popup.ts` | The popup. Asks the service worker for everything it needs from the daemon |
| `src/shared.ts` | Guards, windows, learning, model switching, updates and wire types, bundled from `../obsidian-plugin/src` |

`shared.ts` imports the plugin's source instead of copying it, so both clients follow the same rules. Building the
extension therefore needs the `obsidian-plugin` folder next to it, but not its `node_modules`.

Rich editors keep their own copy of the text. A replacement is first announced with a `beforeinput` event, which editors such as
Slate carry out themselves. If nobody takes it, `execCommand("insertText")` makes the edit and joins the browser's undo history.

## The daemon

Requests come from `chrome-extension://edoihophemphcpaplfnflimocdnfmjom`. The `key` in `static/manifest.json` keeps that ID the same on
every computer. The extension may act on all sites, which it needs to restart in open tabs after an update, but its content security
policy lets its worker and popup connect to the daemon only. Chrome sends this `Origin` on every POST and leaves it out of `GET /health`.

## Tests

```
npm test            unit tests in jsdom
npm run test:e2e    the built extension in your installed Chrome, with a stand-in daemon
```

The browser tests use a temporary profile and ports 18765 and up. They cover textarea, input, React, plain
`contenteditable`, shadow DOM, Lexical, ProseMirror, Slate, Quill and Draft.js.

## Known limits

- **Ctrl+Z in ProseMirror and Quill** can remove the fix together with the words typed just before it, because those editors group
  quick edits into one undo step. Backspace always takes back only the fix.
- **Google Docs and similar canvas editors** do not expose their text, so FlowFix stays out.
- **Editors that set `spellcheck="false"`** are skipped, even when they hold ordinary text.
- **Closed shadow roots** cannot be reached by an extension.
