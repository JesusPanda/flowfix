# FlowFix protocol v1

This is the contract between a FlowFix client (the Obsidian plugin) and the local inference daemon.
The TypeScript side lives in `obsidian-plugin/src/protocol.ts`; if the two disagree, this file wins.

| | |
|---|---|
| Base URL | `http://127.0.0.1:8765` |
| Body | JSON, UTF-8, `Content-Type: application/json` |
| Field names | `snake_case` |
| Unknown fields | Ignored by both sides, so either can add fields without a version bump |

## 1. Rules that apply everywhere

**`doc_version` is opaque and must be echoed.** The client increases it on every document change, across all
open notes, and never reuses a value within a session. When a reply arrives, the client compares it with the
current version and drops the reply if they differ. The daemon stores nothing per version.

**No offsets need to be computed by the daemon.** JavaScript counts UTF-16 units and Python counts code points,
so an emoji shifts every later offset. Text therefore travels as strings that concatenate back to the
original, and batch words are addressed by `id`. `cursor_offset` (UTF-16, absolute in the document) is for logging only.

**A decision is always HTTP 200.** "Nothing to fix" is `action: "keep"`, not an error.

| Status | Meaning | What the plugin does |
|---|---|---|
| 200 | Decision made | Applies or ignores it |
| 403 | Origin or Host rejected (section 8) | Shows offline |
| 422 | Malformed body (FastAPI default) | Drops the request |
| 503 | Model still loading | Shows "loading", retries through `/health` |
| Other 5xx | Daemon bug | Drops the request, keeps typing unaffected |

**Latency budget.** The gap between Space and the next letter is about 80–200 ms, and any keystroke makes the reply
stale. Aim for p95 under 30 ms on `/correct` and under 50 ms on `/correct-batch`, measured at the daemon. A stale
`/correct` is not lost: the same word is offered again in the next batch while it is still in the window.
The plugin gives up on a correction request after 1500 ms and has at most 3 in flight.

**`confidence`** is 0–1, and should be the probability that the *returned action* is right. The plugin applies its own
minimum on top of the daemon's margins:

| Case | Default minimum |
|---|---|
| `error_type: "non_word"` | 0.60 |
| `error_type: "real_word"` | 0.90 |
| A lone capitalized word mid-sentence, non-word only | 0.97 |

Check these against real output before release. `FlowFixEngine` currently reports a softmax over all candidates. With no neural
scorer loaded, that gives `teh` → `the` only 0.29, which the plugin would refuse.

## 2. `GET /health`

Must answer immediately, including while the model loads.

```json
{
  "status": "ok",
  "model": "flowfix-scorer",
  "device": "cuda:0",
  "vram_mb": 812,
  "ready": true,
  "version": "0.1.0",
  "protocol": 1,
  "instance_id": "b1f0c7",
  "can_forget": true
}
```

- `status`: `"ok" | "loading" | "error"`. `ready` is true only when `/correct` will succeed.
- `vram_mb`: number, or `null` on CPU.
- `protocol` (optional): this document's major version, `1`.
- `instance_id` (optional, recommended): random per process start. The plugin re-sends the vocabulary when it changes.
- `can_forget` (optional): true if `/feedback` accepts the "forget" shape of section 5. Older daemons lack it.

The plugin polls every 30 s while online. While offline it backs off from 2 s to 30 s.

## 3. `POST /correct`

One word, sent the moment it is finished.

```json
{
  "doc_version": 418,
  "text_before": "I will meet you at ",
  "target_word": "teh",
  "text_after": " ",
  "cursor_offset": 1204,
  "mode": "space",
  "vault_terms": ["Kaelen Vance"],
  "keystroke_ms": [142, 61, 48]
}
```

| Field | Type | Notes |
|---|---|---|
| `doc_version` | int | Echo it |
| `text_before` | string | Up to 512 units, starting on a word boundary. Can contain newlines. Never starts inside code, math or frontmatter, so fence counting on it is safe |
| `target_word` | string | One word: letters plus internal apostrophes. No surrounding punctuation |
| `text_after` | string | Rest of the line, up to 128 units. Usually just the space or comma that was typed |
| `cursor_offset` | int | Informational |
| `mode` | `"space" \| "delayed" \| "paragraph"` | See below |
| `vault_terms` | string[], optional | Extra terms for this request. **Add** them to the synced vocabulary; do not replace it |
| `keystroke_ms` | number[], optional | `keystroke_ms[i]` is the gap before character `i` of `target_word`. Same length as the word. Omitted if any gap is unknown |

| Mode | Right context | Expected behaviour |
|---|---|---|
| `space` | Normally none | Fix non-words. Be very reluctant on real words |
| `delayed` | 1–3 later words | Non-words and real words |
| `paragraph` | Final: the user pressed Enter | Same as `delayed`; no more context will come |

Response:

```json
{
  "doc_version": 418,
  "action": "replace",
  "replacement": "the",
  "confidence": 0.993,
  "error_type": "non_word",
  "reason": "non_word:symspell",
  "latency_ms": 6.4,
  "candidates": [{ "word": "the", "score": -1.2 }, { "word": "teh", "score": -9.8 }]
}
```

| Field | Type | Notes |
|---|---|---|
| `action` | `"keep" \| "replace"` | |
| `replacement` | string | Required for `replace`. Already cased to match the original. May contain a space (`alot` → `a lot`), never a newline |
| `confidence` | float | See section 1 |
| `error_type` | `"non_word" \| "real_word"`, optional | Drives which threshold and toggle apply. If absent, the plugin uses the prefix of `reason`; if that is unknown too, it assumes `real_word`, the stricter case |
| `reason` | string | `non_word:<source>`, `real_word:<source>`, `protected:<guard>`, or a free-form keep reason |
| `latency_ms` | float | Daemon time only |
| `candidates` | `{word, score}[]`, optional | Best first. Scores are only comparable within one reply |

These reasons are exactly what `FlowFixEngine.correct_word` already emits. `error_type` is
`reason.split(":")[0]` when `action` is `replace`. Words in Italian text get `protected:italian` or, for a clear
misspelling, `non_word:italian`. Convert the engine's `(word, score)` tuples to objects.

## 4. `POST /correct-batch`

Re-scores the last few words now that their right context exists. This is what catches
"I wrote a **world** document" → **word**.

```json
{
  "doc_version": 431,
  "mode": "delayed",
  "text_before": "Yesterday I wrote a ",
  "words": [
    { "id": 0, "word": "world", "gap_after": " " },
    { "id": 1, "word": "document", "gap_after": " " }
  ],
  "text_after": "about ",
  "cursor_offset": 1263
}
```

- The window is exactly `text_before + Σ(word + gap_after) + text_after`.
- `words` has 1–8 entries (normally 1–3), left to right. `id` is unique within the request.
- Words the plugin will not touch (names, code, numbers) are folded into `gap_after`. They are context only.
- `text_after` stops before a word the user is still typing, so half-words never pollute the context.
- `mode` is `delayed`, or `paragraph` after Enter.
- `vault_terms` is accepted as in `/correct`.

Response:

```json
{
  "doc_version": 431,
  "latency_ms": 14.8,
  "results": [
    { "id": 0, "action": "replace", "replacement": "word", "confidence": 0.981,
      "error_type": "real_word", "reason": "real_word:confusion" },
    { "id": 1, "action": "keep", "confidence": 1.0, "reason": "known_word_fast_keep" }
  ]
}
```

Each result has the `/correct` fields minus `doc_version` and `latency_ms`. A missing `id` counts as `keep`.

**Order of work:** fix non-words first, then judge real words with those fixes already in the context. All
accepted results are applied together in a single edit, so they must make sense as a set.

## 5. `POST /feedback`

Three body shapes, told apart by their fields. Apply the change in memory before replying, then persist it.

**Rejection:** the user undid a fix with Backspace, Ctrl+Z, the command or the tooltip.

```json
{ "typed": "world", "suggested": "word", "accepted": false, "error_type": "real_word" }
```

| `error_type` | Daemon must |
|---|---|
| `non_word` | Never offer this pair again, **and** add `typed` to the personal allowlist |
| `real_word` | Never offer this pair again, and **nothing more** |

The split matters. Allowlisting `world` after one rejected fix would permanently switch off every
`world` → `word` correction, and the same for `form`, `their` and so on.

**Self-correction:** the user typed a word, backspaced, and typed a different one.

```json
{ "typed_before_backspace": "becuase", "typed_after_backspace": "because", "typed_before_complete": true }
```

- `typed_before_complete` is false when the user stopped mid-word, for example `wrol` → `world`. Give those less weight.
- The plugin only sends pairs that look like typo repairs: letters only, edit distance 1–2 (1 for words of up to 4 letters),
  not simply a longer version of the same word, and not from code or math.
- A single event may be a change of mind. Require two sightings before a personal pair can override a *real* word. One is
  enough to rank candidates for a non-word.

**Forget:** the user takes back what was learned, for some words or altogether.

```json
{ "forget": ["hsrd"] }
{ "forget": "all" }
```

- For words: remove them from the personal allowlist, and drop the rejected pairs they were `typed` in. Ignore case.
- For `"all"`: also drop every self-correction. Vault terms and `custom` words are not learned, and stay.

Response: `{ "ok": true, "kind": "rejection" }`, with `"self_correction"` or `"forget"` for the others.

While offline the plugin queues up to 100 feedback items and sends them on reconnect. Delivery is at-least-once.

## 6. `POST /vault-vocab`

A full snapshot that replaces the previous one for the same `vault`.

```json
{
  "vault": "Research",
  "titles": ["Kaelen Vance", "Zettelkasten"],
  "aliases": ["KV"],
  "headings": ["Meeting notes"],
  "tags": ["project/flowfix"],
  "custom": ["Annicch"]
}
```

| Group | Daemon should |
|---|---|
| `custom` | Protect always. The user typed these in settings |
| `titles`, `aliases`, `tags` | Offer as correction targets, and protect matching **non-words** |
| `headings` | Offer as weak correction targets only. Headings contain typos too, so never protect from them |

- **A vault term must never protect a dictionary word.** A note called "World" must not disable `world` → `word`.
- Entries are raw. Split them into words before matching: `Kaelen Vance` must protect `Kaelen` alone, and `project/flowfix`
  must yield `flowfix`.
- Entries are unique, 2–80 characters, with at most 20,000 in total. The limit is filled in the table's order.

Response: `{ "ok": true, "accepted": 6, "latency_ms": 1.9 }`.

Sent on startup, on reconnect, on a new `instance_id`, and 10 s after the last vault change if the content differs.

## 6b. `GET /models` and `POST /models/select`

Allows clients (Obsidian settings and Chrome popup) to inspect and switch between FlowFix's three model tiers
(`small`, `medium`, `large`). Default on fresh install is `medium` (32.5M Ettin Two-Tower).

### `GET /models`

```json
{
  "active_tier": "medium",
  "status": "ok",
  "progress": "",
  "deleted_tiers": ["large"],
  "freed_mb": 245.2,
  "tiers": [
    {
      "id": "small",
      "label": "Small (17M — Low RAM)",
      "params_m": 17.3,
      "disk_mb": 35,
      "vram_mb": 36,
      "installed": false,
      "active": false,
      "description": "Fastest and lightest (~7.6 ms); ideal for low-RAM or older PCs."
    },
    {
      "id": "medium",
      "label": "Medium (32M — Recommended)",
      "params_m": 32.5,
      "disk_mb": 65,
      "vram_mb": 66,
      "installed": true,
      "active": true,
      "description": "Default balance: 0.00 broken words/1k, ~9 ms, tiny footprint."
    },
    {
      "id": "large",
      "label": "Large (125M — Max Accuracy)",
      "params_m": 125.2,
      "disk_mb": 250,
      "vram_mb": 255,
      "installed": false,
      "active": false,
      "description": "Best real-word accuracy (79.4%), 0.00 broken words/1k, ~9 ms."
    }
  ]
}
```

- `status`: `"ok" | "downloading" | "loading" | "cleaning" | "error"`.
- `progress`: short human-readable status message while switching (or error detail on `"error"`).

### `POST /models/select`

```json
{ "tier": "large", "delete_others": true }
```

- Starts downloading (if not installed) and hot-swapping to `tier`, then deletes the other tiers' checkpoints and unused HuggingFace caches when `delete_others` is `true` (default `true`).
- Returns `200` immediately when the switch finishes (or `202` if async/in-progress; wait-free polling via `GET /models` or `GET /health` is supported). Response body:

```json
{
  "ok": true,
  "active_tier": "large",
  "status": "ok",
  "deleted_tiers": ["medium"],
  "freed_mb": 64.8,
  "model": "checkpoints/flowfix-two-tower-roberta",
  "vram_mb": 255.0
}
```

If a switch is already in progress, returns `409` `{ "detail": "model switch already in progress" }`.

## 6c. `GET /updates` and `POST /updates/install`

Checks and installs updates from GitHub Releases across **two independent channels** so UI/plugin updates
never force re-downloading models, and model updates never touch UI files:

- **UI channel (`v*` tags, e.g. `v0.1.0`, `v0.1.1`):** Obsidian plugin (`main.js`, `manifest.json`, `styles.css`) and Chrome extension (`flowfix-chrome-extension.zip`).
- **Model channel (`models-v*` tags, e.g. `models-v1`, `models-v2`):** Small / Medium / Large fine-tuned Two-Tower model packs.

### `GET /updates?client_version=0.1.0&force=false`

```json
{
  "checked_at": "2026-12-28T17:25:00Z",
  "ui": {
    "channel": "ui",
    "current_version": "0.1.0",
    "latest_version": "0.1.1",
    "latest_tag": "v0.1.1",
    "update_available": true,
    "published_at": "2026-12-28T17:20:00Z",
    "release_notes": "Compact status bar dot."
  },
  "models": {
    "channel": "models",
    "active_tier": "medium",
    "current_version": "models-v1",
    "latest_version": "models-v1",
    "latest_tag": "models-v1",
    "update_available": false,
    "published_at": "2026-12-28T17:10:00Z",
    "release_notes": "Self-contained BF16 Small/Medium/Large model packs."
  },
  "daemon": {
    "current_version": "0.1.6",
    "latest_version": "0.1.7",
    "update_available": true,
    "note": "v0.1.7 installs when you stop typing"
  }
}
```

- Uses cached GitHub Releases metadata for 15 minutes unless `force=true`.
- `daemon` is the daemon's own code, which it updates by itself from `flowfix-daemon.zip` in the `v*` releases, so there is nothing to install. `note` is optional and says what it is doing or what keeps it from updating. `force=true` also makes it look for a release now. Missing before 0.1.6, where the daemon has to be replaced by hand.
- If GitHub is unreachable, returns `200` with `update_available: false` and an optional `error` string (never breaks typing).

### `POST /updates/install`

```json
{ "target": "ui_obsidian" }
```

`target` is one of:
- `"ui_obsidian"` — downloads `main.js`, `manifest.json`, `styles.css` from the latest `v*` release and returns them in `files` (`{ "main.js": "...", "manifest.json": "...", "styles.css": "..." }`) plus `version` and `tag`, so the Obsidian plugin writes them safely into its own plugin folder via `app.vault.adapter.write` (works on macOS and Windows with zero arbitrary daemon disk writes) and never touches models.
- `"ui_chrome"` — downloads `flowfix-chrome-extension.zip` from the latest `v*` release into every folder a browser on this computer loaded FlowFix from, found through the extension's entry in the browser profiles and recognized by the `key` in its manifest. If there is none, it uses the repo's `chrome-extension/dist/`. Returns `{ ok: true, target: "ui_chrome", version, tag, reload_required: true, dist_dir }`. The extension compares the version in its own `manifest.json` on disk before it calls `chrome.runtime.reload()`, because an older daemon always writes to `chrome-extension/dist/`.
- `"model"` — downloads ONLY the currently active model tier (`small` / `medium` / `large`) from the latest `models-v*` release, hot-swaps onto the GPU, deletes any other unused checkpoints, and updates the persisted `model_version` (may return `202` and report progress via `GET /models`, identical to `POST /models/select`).

## 7. `WS /ws` (optional, reserved)

Not needed for v1 and **not used by the plugin**, which is HTTP only. It is specified so a future OS-wide client can
avoid per-request overhead. Each frame is one JSON object:

```json
{ "id": 7, "type": "correct", "payload": { "...": "body of POST /correct" } }
{ "id": 7, "type": "correct", "status": 200, "payload": { "...": "response body" } }
```

`type` is one of `health`, `correct`, `correct-batch`, `feedback`, `vault-vocab`. `id` pairs replies with requests, and replies may
arrive out of order. The client may send `{ "type": "cancel", "id": 7 }`; the daemon may ignore it. Origin checks
from section 8 apply to the handshake.

## 8. Security

The daemon sees everything the user types, and any web page can try to reach a localhost port.

1. Bind to `127.0.0.1` only, never `0.0.0.0`.
2. Reject a `Host` header other than `127.0.0.1:<port>` or `localhost:<port>`. This stops DNS rebinding.
3. Reject any request whose `Origin` header is present and not `app://obsidian.md` or the pinned Chrome extension ID
   `chrome-extension://edoihophemphcpaplfnflimocdnfmjom`. The Obsidian plugin uses `requestUrl` (no CORS) and the Chrome
   extension sends requests from its MV3 background service worker; an ordinary web page or other extension is rejected with `403`.
   Do **not** enable wildcard CORS.
4. Require `application/json` on POST, so a page cannot send a "simple" cross-site form post.
5. Do not log `text_before`, `target_word` or `text_after` by default.

```python
@app.middleware("http")
async def local_only(request: Request, call_next):
    host = request.headers.get("host", "")
    origin = request.headers.get("origin")
    if host not in {f"127.0.0.1:{PORT}", f"localhost:{PORT}"} or origin not in {None, "app://obsidian.md"}:
        return JSONResponse({"detail": "forbidden"}, status_code=403)
    if request.method == "POST" and not request.headers.get("content-type", "").startswith("application/json"):
        return JSONResponse({"detail": "application/json required"}, status_code=415)
    return await call_next(request)
```

## 9. Request models

```python
class CorrectRequest(BaseModel):
    doc_version: int
    text_before: str
    target_word: str
    text_after: str = ""
    cursor_offset: int = 0
    mode: Literal["space", "delayed", "paragraph"] = "space"
    vault_terms: list[str] | None = None
    keystroke_ms: list[float] | None = None

class BatchWord(BaseModel):
    id: int
    word: str
    gap_after: str = ""

class BatchRequest(BaseModel):
    doc_version: int
    mode: Literal["delayed", "paragraph"] = "delayed"
    text_before: str
    words: list[BatchWord] = Field(min_length=1, max_length=8)
    text_after: str = ""
    cursor_offset: int = 0
    vault_terms: list[str] | None = None

class Rejection(BaseModel):
    typed: str
    suggested: str
    accepted: bool
    error_type: Literal["non_word", "real_word"] | None = None

class SelfCorrection(BaseModel):
    typed_before_backspace: str
    typed_after_backspace: str
    typed_before_complete: bool = True

class Forget(BaseModel):
    forget: Literal["all"] | list[str]

Feedback = Rejection | SelfCorrection | Forget      # required fields are disjoint, so Pydantic picks correctly

class VaultVocab(BaseModel):
    vault: str
    titles: list[str] = []
    aliases: list[str] = []
    headings: list[str] = []
    tags: list[str] = []
    custom: list[str] = []
```
