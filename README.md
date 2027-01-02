# FlowFix

A local, GPU-accelerated, real-time, context-aware typo and real-word auto-corrector built for fast typing — with a **3-tier fine-tuned Two-Tower Context+Character Ranker** (`small` 17M / `medium` 32M / `large` 68M SpellEttin, sub-2 ms GPU CUDA Graphs & 10–26 ms CPU), a localhost inference daemon, an **Obsidian plugin**, and a **Chrome extension**.

## What FlowFix Does

- **Fixes fast-typing typos automatically** — 1/2/3-edit keyboard slips (`wringly` → `wrongly`, `reasehrh` → `research`), dropped/doubled letters (`flaggs`, `basicaly`), and phonetic mistakes (`kash` → `cache`).
- **Fixes real-word context errors** — catches valid dictionary words that don't fit the sentence (`world` → `word`, `know` → `now`, `here` → `where`, `thing` → `think`) via **delayed trailing lookahead** (1–3 words behind the cursor).
- **Protects what must never be touched** — proper names (first + last names, honorifics, diacritics), numbers/dates/versions, code, LaTeX math, URLs, filenames, YAML frontmatter, wikilinks, tags, casual slang (`lowkey`, `idk`), password fields, and your Obsidian vault vocabulary.
- **Understands when you switch to Italian** — works out from the surrounding words whether you are writing English or Italian, leaves correct Italian alone, and fixes only clear Italian misspellings (`sorela` → `sorella`, `perche` → `perché`). Other languages are not recognized yet.
- **Learns from your backspaces** — pressing Backspace right after a fix reverts it and remembers not to repeat it (once you have typed another word, it just deletes); manually correcting `X` → `Y` updates your personal confusion table.
- **100% local & private** — runs strictly on `127.0.0.1:8765` with `Host` and pinned `Origin` checks (`app://obsidian.md` and `chrome-extension://edoihophemphcpaplfnflimocdnfmjom` only; web pages and other extensions get `403`).

## Model Tiers (Small / Medium / Large — FlowFix v2)

Benchmarked on RTX 5080 (16 GB), RTX 3060 (12 GB), and CPU ([docs/benchmark-report.md](docs/benchmark-report.md)). All three tiers ship as deduplicated per-channel INT8 `.safetensors` (dequantized to BF16 at load for CUDA Graph inference) with **0.00 broken clean words per 1,000**:

| Tier | Flag | Params | Disk (INT8) | VRAM | F0.5 (per-word / `correct_text`) | Non-Word | Real-Word | Broken / 1k | Latency E2E p50 (5080 / 3060 / CPU) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Small** *(low-RAM / CPU)* | `--tier small` | 17.3M | **20.3 MB** | **52 MB** | **95.62%** / **95.71%** | 89.6% / 90.0% | 75.0% | **0.00** | **1.22 ms / 1.25 ms / 10.3 ms** |
| **Medium** *(default, recommended)* | `--tier medium` | 32.5M | **34.9 MB** | **81 MB** | **95.90%** / **96.08%** | 91.0% / 91.9% | 75.0% | **0.00** | **1.29 ms / 1.56 ms / 15.7 ms** |
| **Large** *(max accuracy, SpellEttin)* | `--tier large` | 68.9M | **69.8 MB** | **152 MB** | **96.26%** / **96.44%** | 92.4% / 93.4% | **76.5%** | **0.00** | **2.18 ms / 2.42 ms / 26.0 ms** |

You don't need to keep all three models on disk. Switch tiers anytime from **Obsidian Settings → FlowFix** or the **Chrome Extension popup**: FlowFix downloads the selected model pack from GitHub Releases, hot-swaps to it on your GPU, and automatically deletes the other unused checkpoints.

## Repository Layout

- `engine/` — Autocorrect engine, Two-Tower ranker, training script, and FastAPI daemon (`guards.py`, `candidates.py`, `italian.py`, `compact.py`, `scorers.py`, `two_tower.py`, `corrector.py`, `daemon.py`, `updater.py`, `self_update.py`, `noise_generator.py`, `train_two_tower.py`)
- `obsidian-plugin/` — CodeMirror 6 Obsidian plugin (`flowfix`, TypeScript + esbuild, 227 tests)
- `chrome-extension/` — Manifest V3 Chrome extension (`dist/` ready to load unpacked)
- `scripts/start-daemon.ps1` — PowerShell launcher with `-Tier small|medium|large`
- `scripts/profile-memory.py` — Shows what the daemon's memory goes to and how fast corrections are (`--device mps|cpu|cuda:0`)
- `tests/test_engine.py` — Model-independent engine tests (run these when trying a new model architecture)
- `tests/test_daemon_protocol.py` — Daemon protocol & security middleware integration tests
- `tests/test_self_update.py` — The daemon replacing its own code, and going back
- `docs/`
  - [Benchmark Report](docs/benchmark-report.md) — Full 37-model RTX 5080 & RTX 3060 benchmark results
  - [Protocol v1 Spec](docs/protocol.md) — HTTP/WS API contract between clients and the local daemon
  - [Universal macOS & Windows App Analysis](docs/universal-app-analysis.md) — Feasibility, OS APIs, limits, and usability trade-offs

## Quickstart

### 1. Start the Local Daemon

```powershell
# Default: Medium tier (Ettin-32M Two-Tower v2, ~35 MB disk, ~1.3 ms GPU / ~16 ms CPU) — or whatever tier you last picked in Obsidian/Chrome
.\scripts\start-daemon.ps1

# Or force a specific tier on startup:
.\scripts\start-daemon.ps1 -Tier small
.\scripts\start-daemon.ps1 -Tier large
```

#### Updates

From 0.1.6 on, the daemon updates itself. It looks for a release a minute after it starts and every 6 hours, checks the download
against the checksum GitHub lists, tries to start the new code next to the old, waits until you have not typed for 30 seconds,
then swaps `engine/` and restarts. That takes a few seconds. If the new version cannot load its model or keeps ending early, the
daemon goes back to the old one and skips that release. Models, the Python environment and what it learned are not touched.

- **Git clones** are fast-forwarded to the release instead, and only on `master` without changes or commits of your own.
- **New Python packages** are never installed by themselves. The daemon stays on its version and names the missing package.
- **Status** is in **Settings → FlowFix → Updates → Daemon** in Obsidian, in the Chrome popup, and in `.update/log.txt`.
- **To turn it off**, start the daemon with `--no-self-update` or set `FLOWFIX_SELF_UPDATE=0`.

A daemon older than 0.1.6 has to be replaced once by hand: `git pull` in a clone, or else unzip `flowfix-daemon.zip` from the
[releases](https://github.com/JesusPanda/flowfix/releases) over its folder. Then restart it.

### 2. Automated GitHub Builds & Releases

Every push to `master` runs [`.github/workflows/build-and-release.yml`](.github/workflows/build-and-release.yml) to build and test both the **Obsidian plugin** (227 tests) and the **Chrome MV3 extension** (180 tests), uploading downloadable bundles as workflow artifacts. Tagging `v*` (or running the workflow manually with `create_release=true`) publishes `flowfix-obsidian-plugin.zip`, BRAT-compatible `main.js`/`manifest.json`/`styles.css`, `flowfix-chrome-extension.zip`, and the daemon's code as `flowfix-daemon.zip` directly to GitHub Releases.

### 3. Retrain Any Tier (with Teacher-Filtered KD & INT8 Export)

```powershell
.venv\Scripts\python.exe engine\train_two_tower.py --backbone jhu-clsp/ettin-encoder-68m --output-dir checkpoints\flowfix-two-tower-ettin68m --device cuda:0 --save-int8
.venv\Scripts\python.exe engine\train_two_tower.py --backbone jhu-clsp/ettin-encoder-32m --output-dir checkpoints\flowfix-two-tower-ettin32m --device cuda:0 --save-int8
.venv\Scripts\python.exe engine\train_two_tower.py --backbone jhu-clsp/ettin-encoder-17m --output-dir checkpoints\flowfix-two-tower-ettin17m --device cuda:0 --save-int8
```

### 4. Tests

```powershell
# The daemon's updates of its own code (no network, no checkpoint)
.venv\Scripts\python.exe tests\test_self_update.py

# Engine tests: candidates, window logic, split/merge, INT8 safetensors, masked-LM runner (no checkpoint needed)
.venv\Scripts\python.exe tests\test_engine.py

# Daemon protocol + security middleware tests
.venv\Scripts\python.exe tests\test_daemon_protocol.py --arch two_tower --model checkpoints\flowfix-two-tower-ettin32m --device cuda:0

# Obsidian plugin (227 tests) & Chrome extension (180 tests)
cd obsidian-plugin && npm test
cd chrome-extension && npm test
```
