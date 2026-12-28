# FlowFix

A local, GPU-accelerated, real-time, context-aware typo and real-word auto-corrector built for fast typing — with a **3-tier fine-tuned Two-Tower Context+Character Ranker** (`small` 17M / `medium` 32M / `large` 125M), a localhost inference daemon, an **Obsidian plugin**, and a **Chrome extension**.

## What FlowFix Does

- **Fixes fast-typing typos automatically** — 1/2/3-edit keyboard slips (`wringly` → `wrongly`, `reasehrh` → `research`), dropped/doubled letters (`flaggs`, `basicaly`), and phonetic mistakes (`kash` → `cache`).
- **Fixes real-word context errors** — catches valid dictionary words that don't fit the sentence (`world` → `word`, `know` → `now`, `here` → `where`, `thing` → `think`) via **delayed trailing lookahead** (1–3 words behind the cursor).
- **Protects what must never be touched** — proper names (first + last names, honorifics, diacritics), numbers/dates/versions, code, LaTeX math, URLs, filenames, YAML frontmatter, wikilinks, tags, casual slang (`lowkey`, `idk`), password fields, and your Obsidian vault vocabulary.
- **Learns from your backspaces** — pressing Backspace right after a fix reverts it and remembers not to repeat it; manually correcting `X` → `Y` updates your personal confusion table.
- **100% local & private** — runs strictly on `127.0.0.1:8765` with `Host` and pinned `Origin` checks (`app://obsidian.md` and `chrome-extension://edoihophemphcpaplfnflimocdnfmjom` only; web pages and other extensions get `403`).

## Model Tiers (Small / Medium / Large)

Selected from a 37-model multi-GPU benchmark on RTX 5080 (16 GB) and RTX 3060 (12 GB) ([docs/benchmark-report.md](docs/benchmark-report.md)):

| Tier | Flag | Params | VRAM | F0.5 | Precision | Non-Word | Real-Word | Broken / 1k | Latency (5080 / 3060) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Small** *(low-RAM / weak PCs)* | `--tier small` | 17.3M | **67 MB** | 92.48% | **99.0%** | 79.2% | 54.4% | 0.97 | **~7.6 ms** (3060) |
| **Medium** *(best size/quality)* | `--tier medium` | 32.5M | **124 MB** | 93.94% | **99.1%** | 81.5% | 66.2% | **0.00** | **9.2 ms / 9.3 ms** |
| **Large** *(default, best overall)* | `--tier large` | 125.2M | **488 MB** | **94.86%** | **98.7%** | 82.9% | **79.4%** | **0.00** | **9.0 ms / 10.1 ms** |

## Repository Layout

- `engine/` — Autocorrect engine, Two-Tower ranker, training script, and FastAPI daemon (`guards.py`, `candidates.py`, `scorers.py`, `two_tower.py`, `corrector.py`, `daemon.py`, `noise_generator.py`, `train_two_tower.py`)
- `obsidian-plugin/` — CodeMirror 6 Obsidian plugin (`flowfix`, TypeScript + esbuild, 175 tests)
- `chrome-extension/` — Manifest V3 Chrome extension (`dist/` ready to load unpacked)
- `scripts/start-daemon.ps1` — PowerShell launcher with `-Tier small|medium|large`
- `tests/test_daemon_protocol.py` — Daemon protocol & security middleware integration tests
- `docs/`
  - [Benchmark Report](docs/benchmark-report.md) — Full 37-model RTX 5080 & RTX 3060 benchmark results
  - [Protocol v1 Spec](docs/protocol.md) — HTTP/WS API contract between clients and the local daemon
  - [Universal macOS & Windows App Analysis](docs/universal-app-analysis.md) — Feasibility, OS APIs, limits, and usability trade-offs

## Quickstart

### 1. Start the Local Daemon

```powershell
# Large tier (default — RoBERTa Two-Tower, 488 MB VRAM, ~9 ms)
.\scripts\start-daemon.ps1

# Medium tier (Ettin-32M Two-Tower, 124 MB VRAM, ~9.2 ms)
.\scripts\start-daemon.ps1 -Tier medium

# Small tier (Ettin-17M Two-Tower, 67 MB VRAM, ~7.6 ms — great for weak PCs)
.\scripts\start-daemon.ps1 -Tier small -Device cuda:1
```

### 2. Retrain Any Tier (~3–4 min on a single GPU)

```powershell
.venv\Scripts\python.exe engine\train_two_tower.py --backbone FacebookAI/roberta-base --output-dir checkpoints\flowfix-two-tower-roberta --device cuda:0
.venv\Scripts\python.exe engine\train_two_tower.py --backbone jhu-clsp/ettin-encoder-32m --output-dir checkpoints\flowfix-two-tower-ettin32m --device cuda:0
.venv\Scripts\python.exe engine\train_two_tower.py --backbone jhu-clsp/ettin-encoder-17m --output-dir checkpoints\flowfix-two-tower-ettin17m --device cuda:0
```

### 3. Tests

```powershell
# Daemon protocol + security middleware tests
.venv\Scripts\python.exe tests\test_daemon_protocol.py --arch two_tower --model checkpoints\flowfix-two-tower-roberta --device cuda:0

# Obsidian plugin (175 tests)
cd obsidian-plugin && npm test
```
