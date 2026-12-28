# FlowFix everywhere: a macOS + Windows desktop app

Feasibility and architecture, as of 28 December 2026.

**How to read this.** Claims with a numbered link come from a source read for this report. Everything else, including all effort
figures, is engineering judgement and should be tested in the Phase 0 spike. Effort assumes one engineer with
native desktop experience. Coding agents shorten the coding, but not app-by-app testing, identity checks, Apple's
approval or reputation building.

## 1. Verdict

**It can be built, but "everywhere" is the wrong target.** The model is the easy part. The hard part is replacing text safely
inside other people's apps, and no single OS mechanism does that everywhere.

- **Reading keys and text is well supported. Replacing text is not.** On Windows the accessibility API can read text ranges but
  cannot write them, so the hook approach ends in simulated keystrokes.
- **macOS has just become much harder.** From macOS 27.3, a newly installed typing tool no longer gets a simple Accessibility
  switch. It must pass a far more alarming approval flow, unless Apple grants it an assistive-technology entitlement [1][2].
- **The best next step is not an OS app.** A browser extension and a VS Code extension reuse the current daemon and protocol, have
  real edit APIs, and cover much of what people type, without keylogger-style permissions.
- **If you do build it, start on Windows** with a short list of verified apps, and use suggestions rather than automatic
  replacement wherever replacement cannot be verified.

| Goal | Effort | Confidence |
|---|---|---|
| Browser extension (Chrome, Edge) | 3–5 weeks | High |
| Windows private beta, about 8 verified apps | 2–3 months | Medium |
| macOS private beta, about 8 verified apps | 2–3 months, plus Apple's timeline | Low to medium |
| Public release on both | 7–10 months in total | Low to medium |
| Full TSF and IMK input methods on top | 5–9 months more | Low |
| Keeping it working afterwards | A third to half of one engineer | Medium |

## 2. macOS mechanisms

### 2.1 Event tap + Accessibility

A `CGEventTap` watches keys. `AXUIElement` finds the focused field, reads the text around the cursor, and can replace a selected
range in apps that implement it. Otherwise the app posts Backspaces and Unicode key events.

**Good:** works across the most apps, gives real context, and is what tools such as Cotypist rely on [3].

**Bad:**

- **Permissions in 27.3.** Apple split the old permission in two: *Accessibility*, for apps with an assistive-technology
  entitlement, and *System & App Protection Override*, for everything else [1][2]. Under the second, the user either picks each app
  FlowFix may control, or chooses to bypass protections, which needs a password and warns that the app can "capture every
  keystroke" [4]. A persistent indicator shows while it is in use [2].
- **Who escapes that.** Existing grants stay in effect, and apps Apple already knows keep the old experience [1]. FlowFix would be new, so it
  gets neither. Apple says developers of assistive technology can request an entitlement, with details to follow [1].
- **What is still unknown.** A text-expander developer asked Apple exactly which calls trigger the override: the tap, posting
  events, or both. The replies I could read do not settle it [5].
- **A tap can freeze input.** Developers report that revoking permission while an active tap is running can lock up the keyboard
  and mouse [6]. Use a listen-only tap, which avoids this.
- **Electron needs waking up.** Its accessibility tree is off until assistive technology is detected. A third-party app can turn it on by
  setting `AXManualAccessibility` [7], at some cost to that app's speed.
- The Mac App Store sandbox is a poor fit. Plan on direct distribution.

### 2.2 InputMethodKit (IMK)

FlowFix becomes an input source, like a Japanese or Pinyin keyboard. It receives keys from the text system and can insert text with
a replacement range.

**Good:** a sanctioned way to change text. No Accessibility grant is needed for the text it handles. Replacement is one operation, not a string of Backspaces.

**Bad:**

- It **replaces the user's keyboard layout** in the input menu, so FlowFix must reproduce every layout, dead key and shortcut.
- Users who already use an input method cannot use both.
- Apps differ in how much surrounding text they reveal and whether they honour the replacement range. Terminals and custom editors are weakest.
- Documentation is thin and debugging is slow, since it runs as a system-managed process.

**Use it** as a later, optional mode if the 27.3 permission flow proves too costly.

### 2.3 NSSpellServer

A background service that provides spell checking to other apps [8]. The user selects it as their spelling provider.

**Good:** no keyboard access, no scary permission, no injected keys. Electron uses the native macOS checker [9], so it can reach
Electron apps too.

**Bad:**

- **It advises; the host app decides.** You get underlines and suggestions. Automatic replacement happens only where the host
  implements it, mainly native text views.
- No control over timing, no Backspace learning, no highlight, and no reliable signal that a fix was rejected.
- It is an old API with rough edges. One developer found that grammar requests never reached their service [10].
- Apps with their own engine, such as Word and Google Docs, ignore it.

**Use it** as a cheap, low-risk companion, not as the product. About 2–3 weeks.

## 3. Windows mechanisms

### 3.1 Keyboard hook + UI Automation + SendInput

`WH_KEYBOARD_LL` watches keys, UI Automation (UIA) reads the field, and `SendInput` types the correction.

**Good:** quick to build, no input source for users to switch to, no permission prompt. Chromium browsers have shipped native UIA support by default since
version 138 [11], which makes reading text in Chrome and Edge far more dependable.

**Bad:**

- **UIA cannot write text into a range.** `IUIAutomationTextPattern` reads and selects. `ValuePattern.SetValue` replaces the whole field,
  losing the cursor, formatting and undo history. Hence `SendInput`.
- **Slow hooks vanish.** If the hook overruns its limit, capped at 1000 ms, Windows can remove it silently, and the app
  cannot detect that [12]. The callback must only queue the key and return. Raw Input avoids this for pure observation.
- **Elevated apps are out of reach.** `SendInput` cannot reach a higher-integrity window, and the failure gives no specific error [13].
- **It looks like a keylogger** to security software (section 6).

### 3.2 Text Services Framework (TSF)

The modern input-method platform. FlowFix ships a COM DLL, called a TIP, that Windows loads **inside every app** that accepts text.

**Good:** the only Windows route with real document edits: lock, read the range, replace it, unlock. Best with IMEs, undo and
rich text.

**Bad:**

- **A crash is the host's crash.** A bug in the DLL takes down Word or Chrome with it.
- It needs x86, x64 and ARM64 builds, and an installer that registers all of them.
- It inherits each app's sandbox. Microsoft warns that an IME which tries to get around app-container rules "may be treated as
  malware and blocked" [14], so talking to the daemon needs a properly permissioned named pipe.
- Older controls and custom editors expose little or no surrounding text.
- As a keyboard TIP it must be selected as the input method. Whether a TIP in a non-keyboard category can run alongside the
  user's normal keyboard is worth a spike, because it would remove the biggest adoption barrier.

**Use it** as the long-term Windows engine, only once demand is proven.

### 3.3 Spell Checking Provider API

A COM provider registered with Windows, which runs it out of process in a restricted security context [15].

**Good:** sanctioned, no hooks, no injection. The API has a "replace" action, defined as a correction for which the user "does not need to be
prompted" [16]. Chromium uses the Windows checker where language packs allow, falling back to Hunspell [17].

**Bad:**

- As on macOS, the host decides whether to apply a replacement. Most only draw a squiggle.
- The documentation does not say plainly that third-party providers may return the replace action, or that a provider in that
  restricted context can reach a local daemon. Test both.
- Electron uses its own Hunspell dictionaries on Windows [9], so Slack, Obsidian and VS Code are not reached.
- Word uses its own proofing tools.

### 3.4 Side by side

| | Tap/hook + accessibility | Input method (IMK / TSF) | Spell provider |
|---|---|---|---|
| Automatic fixes | Yes, simulated keys in many apps | Yes, real edits | Only if the host does it |
| Delayed fix 1–3 words back | Risky | Good where context is exposed | Not controllable |
| Backspace undo and learning | Yes | Yes | No |
| Trust barrier | Very high | High: becomes the keyboard | Low |
| Antivirus risk | High | Medium | Low |
| Worst failure | Damages text | Crashes or blocks typing in the host | Wrong underline |
| Effort per OS to a solid beta | 2–3 months | 3–5 months | 2–3 weeks |

## 4. What breaks where

**Auto** = safe to replace after verification. **Suggest** = show the fix, apply it on a hotkey. **Off** = do not run.
Mac cells marked † reflect Cotypist's published compatibility list [3], which is good evidence of what accessibility exposes. All other
cells are expectations to confirm.

| App | macOS tap + AX | Windows hook + UIA | Main problem | Start with |
|---|---|---|---|---|
| Notes, TextEdit, Mail / Notepad | Works † | Works | Few | Auto |
| Chrome, Edge text fields | Works † | Works | Each site has its own editor and may undo or duplicate injected edits | Extension instead |
| Google Docs | Needs its screen-reader mode † | Same | Text is drawn on a canvas | Off |
| Slack | Partial † | Partial | Rich editor; Enter sends | Suggest |
| Obsidian | Works † | Uncertain. Users report Grammarly could read but not correct [18] | Brackets close themselves; list and Markdown handling | Use the plugin; block FlowFix desktop here |
| VS Code, Cursor | Main editor hidden until a setting is on † | Same | Code is not prose; completion popups | Off, or an extension |
| Word | Works † | Reads well | Built-in AutoCorrect fights FlowFix; track changes records every Backspace | Suggest, later a Word add-in |
| Terminal, iTerm | Partly: AI tool prompts by default † | Varies | A changed command can destroy data; hidden password prompts | Off |
| Ghostty, Warp, Kitty, Zed | Not supported † | Unlikely | Text not exposed | Off |
| Games, full-screen | No | No | Anti-cheat may treat hooks and injected input as cheating, risking the user's account | Off; pause the hook |
| Remote desktop, VMs | Not visible † | Not visible | Only a picture of the text; two copies may both correct | Off |
| Elevated windows | n/a | Blocked | Integrity levels [13] | Off |
| Password managers, banking | Must not run | Must not run | Trust | Off, not configurable |

The rule for unknown apps should be **Off**, with a one-click "try suggestions here".

## 5. Synchronization: the real engineering problem

In Obsidian, a fix is one transaction checked against an exact document version. Across apps there is no version, no lock and no
transaction. Sending "Backspace × 6, then `word `" assumes that nothing changed in between.

| Bug | How it happens | Defence |
|---|---|---|
| Interleaving | The user types `d` while Backspaces are in flight, so the wrong letters go | Re-read just before writing; on Windows send all keys in one `SendInput` call, which user input cannot interrupt; abort if any key arrived |
| Wrong message | Enter sends the chat, then the fix lands in the next, empty message | Enter, Tab, click or focus change cancels all pending work |
| Wrong window | Focus moves during the 20 ms model call | Bind each request to a window and element; compare again before writing |
| Held modifier | Shift is still down, so Backspace becomes Shift+Backspace | Wait for modifiers to be released |
| Miscounted Backspaces | An emoji or accented letter is one Backspace but several code units | Count grapheme clusters; skip anything outside plain words |
| Popup takes the keys | A completion menu is open and the space accepts an entry | Suggest only where popups are common |
| Double correction | Word, the OS or a phone-style keyboard also corrects | Detect and yield; ask users to turn one off |
| Undo damage | Ctrl+Z steps back through six Backspaces | Prefer one accessibility replace; keep FlowFix's own undo |
| Own echo | The hook sees FlowFix's keys as typing | Tag injected events and ignore them |
| Stale tree | Accessibility text lags behind the screen | Compare with the typed-key buffer; if they differ, do nothing |
| IME composition | Injected keys commit or destroy half-composed text | Turn off while composing |

The common defence is **compare-and-replace**: read the exact text, confirm it matches what was sent to the model, replace, read back, and
undo on mismatch. If an app cannot support those reads, it does not get automatic fixes.

**Delayed fixes are the worst case.** Changing `world` two words back by simulated keys means deleting and retyping everything since, or
moving the cursor visibly. FlowFix's best feature is the one injection does worst. Outside true range edits, show it as a
suggestion.

**Latency.** Expect roughly 5–40 ms to read context, 10–30 ms for the model and 5–30 ms to write. That fits a normal pause after Space but
not fast typing, so many fixes will be dropped as stale. That is correct behaviour. Never delay the user's keys to win the race.

## 6. Privacy, security software and trust

**Passwords.** Use every signal, and treat uncertainty as "no":

- macOS: stop when secure input is on or the field is a secure text field. Secure input can also get stuck on, commonly
  because of a password manager [19], so show "paused by macOS" rather than failing silently.
- Windows: check UIA's `IsPassword`, and the password input scope under TSF.
- Neither sees a `sudo` prompt in a terminal, a one-time code, a card number, or a site that fakes a password box with a text field. This is why
  unknown apps must default to Off.
- Never write typed text to disk. Keep a small in-memory buffer and clear it on focus change, lock and sleep.

**The daemon must change.** An open localhost port is acceptable for one plugin. For an app that sees all typing, use a
Unix socket or named pipe restricted to the current user, with a per-install secret.

**Antivirus and EDR.** A global hook, synthetic input, a background process and a Python bundle with no reputation is close to the textbook keylogger
profile. Expect detections even with honest code.

- Sign every binary from the first beta, with one stable identity. Do not use packers or self-extracting Python bundles.
- Submit false positives to Microsoft's portal [20], and test each release against common engines.
- Expect managed work computers to block it. Enterprise use means documentation, allowlisting and probably a security review.
- Publish the capture code or commission an audit. For this category, trust is a feature.

## 7. Signing and distribution

| | Requirement | Cost |
|---|---|---|
| Apple Developer Program | Developer ID certificate; hardened runtime; notarization | Typically $99 a year, with no extra charge for notarization [21] |
| Apple assistive entitlement | Request to Apple; process not yet published [1] | Time, and it may be refused |
| Azure Artifact Signing | Identity check of 1–30 business days [22] | From $9.99 a month [23] |
| Traditional Windows certificate | Hardware or cloud key storage | A few hundred dollars a year; check current quotes |

- **Who can use Artifact Signing.** Individuals must be in the US or Canada. Organizations also qualify in the EU, the UK and several other
  countries [22]. A solo developer in the EU therefore needs a registered business, or a traditional certificate.
- **Do not buy an EV certificate to skip SmartScreen.** Microsoft says EV no longer does that. Reputation takes several weeks and
  hundreds of clean installs [23].
- **Microsoft Store apps** avoid SmartScreen download warnings [23], but test early whether a hook-based app passes review.
- Unsigned files can be blocked outright by Smart App Control [23].
- Reading higher-integrity windows needs a `uiAccess` manifest, a signature and a Program Files install. Not worth it for v1.

## 8. Recommended architecture

```
┌──────────────────────── FlowFix desktop (Tauri 2, Rust) ────────────────────────┐
│  Tray + settings UI        Policy engine                 Correction core        │
│  onboarding, app list      app tiers, password rules,    versions, stale drop,  │
│  pause, history            thresholds, ignore list       undo, learning         │
└──────────────┬──────────────────────────┬──────────────────────────┬────────────┘
               │ TextTarget trait         │                          │ pipe / socket
   ┌───────────┴───────────┐  ┌───────────┴───────────┐   ┌──────────┴───────────┐
   │ Windows bridge        │  │ macOS bridge          │   │ Inference process    │
   │ Raw Input / LL hook   │  │ listen-only tap       │   │ native runtime, GPU  │
   │ UIA read, SendInput   │  │ AX read and replace   │   │ no Python shipped    │
   │ later: TSF TIP        │  │ later: IMK, spelling  │   └──────────┬───────────┘
   └───────────────────────┘  └───────────────────────┘              │ same protocol
                                  Browser, VS Code and Obsidian extensions
```

The key abstraction makes unsafe writes impossible by design:

```rust
trait TextTarget {
    /// Text around the cursor plus an identity for the exact field.
    fn snapshot(&self) -> Option<Snapshot>;
    /// Replaces only if the field still matches the snapshot. Never writes blindly.
    fn replace_if_unchanged(&self, snap: &Snapshot, range: Range, text: &str) -> Result<(), Stale>;
    fn capability(&self) -> Capability; // Auto | Suggest | Off
}
```

- **Rust and Tauri** give one codebase with direct access to the Win32 and macOS APIs, a small signed binary, and no runtime to flag. The UI is a small
  part of the work, so the choice of UI framework matters little.
- **Run capture and inference in separate processes.** A GPU driver crash must never touch the keyboard.
- **Replace the Python daemon** before shipping. Python with CUDA is gigabytes in size and NVIDIA-only. Export the model to a native runtime with
  GPU and CPU back ends, and use Metal on Macs.
- **Reuse** the protocol's modes, stale-reply rule and feedback semantics. The Markdown guards become one policy among several.

## 9. Phased path

| Phase | Work | Effort | Continue only if |
|---|---|---|---|
| **0. Spike** | Prove compare-and-replace in 5 Windows apps; on a clean macOS 27.3, learn which calls trigger the override; request the entitlement; test both spell providers | 2–3 weeks | No corrupted text in 10,000 scripted fixes per app |
| **1. Extensions** | Browser extension, then VS Code for comments and Markdown, on the current daemon | 3–5 weeks | People keep it on for a month |
| **2. Windows beta** | Tray app, tiers, passwords, suggestions, signing, about 8 apps | 2–3 months | Fewer than 1 in 50 fixes undone; no security detections |
| **3. macOS beta** | The same on listen-only tap + AX | 2–3 months | Entitlement granted, or onboarding completion is acceptable without it |
| **4. Public release** | Native inference, updates, crash reports without text, test farm | 2–3 months | – |
| **5. Deep integration** | TSF, IMK | 5–9 months | Demand justifies being an input method |

**Stop signals.** Stop or stay with extensions if the spike cannot reach zero corruption, if Apple refuses the entitlement and new users
abandon the override flow, or if major security products keep flagging signed builds.

**Decision for now:** finish Obsidian, then build the browser extension. Run the Phase 0 spike alongside it, because macOS 27.3 is the
largest unknown and Apple's answer is slow to get.

## 10. Limits of this report

- Nothing here was prototyped, and the app matrix was not tested.
- Apple's 27.3 release notes and two related forum threads could not be opened. One secondary source says 27.3 has shipped [24], and Apple's enterprise page
  already lists its changes [2]. Check the current state before planning around it.
- Apple's InputMethodKit pages returned no content, so section 2.2 rests on general knowledge of the API.

## Sources

1. [Apple Developer News, 16 November 2026](https://developer.apple.com/news/?id=oqng0zjk)
2. [Apple: What's new for enterprise in macOS Golden Gate 27](https://support.apple.com/en-us/148830)
3. [Cotypist: App compatibility](https://cotypist.app/compatibility)
4. [Apple Support 149699: System & App Protection Override](https://support.apple.com/en-us/149699)
5. [Apple Developer Forums 859368: text expander and the override](https://developer.apple.com/forums/thread/859368)
6. [Apple Developer Forums 844416: input unresponsive after revoking Accessibility](https://developer.apple.com/forums/thread/844416) (search summary only)
7. [Electron: Accessibility](https://www.electronjs.org/docs/latest/tutorial/accessibility)
8. [Apple: NSSpellServer](https://developer.apple.com/documentation/foundation/nsspellserver)
9. [Electron: Spellchecker](https://www.electronjs.org/docs/latest/tutorial/spellchecker)
10. [Apple Developer Forums 801050: grammar checking never requested](https://developer.apple.com/forums/thread/801050) (search summary only)
11. [Chrome: Native UI Automation for Windows](https://developer.chrome.com/blog/windows-uia-support-update)
12. [Microsoft: LowLevelKeyboardProc](https://learn.microsoft.com/en-us/windows/win32/winmsg/lowlevelkeyboardproc)
13. [Microsoft: SendInput](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-sendinput)
14. [Microsoft: IME requirements](https://learn.microsoft.com/en-us/windows/apps/develop/input/input-method-editor-requirements)
15. [Microsoft: About the Spell Checking API](https://learn.microsoft.com/en-us/windows/win32/intl/about-the-spell-checker-api)
16. [Microsoft: CORRECTIVE_ACTION](https://learn.microsoft.com/en-us/windows/win32/api/spellcheck/ne-spellcheck-corrective_action)
17. [Chromium: Spellcheck](https://chromium.googlesource.com/chromium/src/+/master/components/spellcheck/spellcheck.md)
18. [Obsidian Forum: Grammarly desktop](https://forum.obsidian.md/t/integration-with-new-grammarly-desktop-app/27424) (search summary only)
19. [Espanso: Secure input](https://espanso.org/docs/troubleshooting/secure-input/)
20. [Eric Lawrence: Security software false positives](https://textslashplain.com/2026/01/27/microsoft-defender-false-positives/) (search summary only)
21. [Apple Developer Forums 746992: membership and notarization fees](https://developer.apple.com/forums/thread/746992) (search summary only)
22. [Microsoft: Artifact Signing quickstart](https://learn.microsoft.com/en-us/azure/artifact-signing/quickstart)
23. [Microsoft: SmartScreen reputation](https://learn.microsoft.com/en-us/windows/apps/package-and-deploy/smartscreen-reputation)
24. [Recall.ai: macOS 27.3 Accessibility changes](https://recall.ai/blog/ax-app-access)
