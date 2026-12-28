# FlowFix

A local, GPU-accelerated, real-time, context-aware typo and real-word auto-corrector built for fast typing — with an Obsidian plugin, a localhost inference daemon, a custom fine-tuned Two-Tower Context+Character Ranker, and a 29-model multi-GPU benchmark suite.

## What FlowFix Does

- **Fixes messy fast-typing errors automatically** — 1/2/3-edit keyboard slips (`wringly` → `wrongly`, `reasehrh` → `research`, `comontines` → `components`), dropped/doubled letters (`flaggs`, `basicaly`), and phonetic typos (`kash` → `cache`).
- **Fixes real-word context errors** — catches valid dictionary words that are wrong in context (`world` → `word`, `know` → `now`, `here` → `where`, `thing` → `think`) using **delayed trailing lookahead** (1–3 words behind the cursor so right-hand context is visible).
- **Protects what must never be touched** — proper names (first + last names, honorifics, diacritics), numbers/dates/units, code blocks, inline code, LaTeX math, URLs, filenames, YAML frontmatter, wikilinks, tags, casual slang (`lowkey`, `idk`), and your Obsidian vault's own vocabulary.
- **Learns from your typing automatically** — pressing Backspace right after an auto-fix reverts it and remembers not to repeat it; typing `X`, backspacing, and typing `Y` feeds a personal confusion table.
- **100% local & private** — runs on `127.0.0.1:8765` with strict `Host`/`Origin` security checks and zero cloud calls.

## Benchmark Highlights (RTX 5080 & RTX 3060)

Evaluated across **37 model configurations** (11M–800M parameters, MLM / Causal / Seq2Seq / Two-Tower) on 285 gold-labeled sentences (279 edits + 1,033 clean preservation words):

| Model | Arch | Params | VRAM | F0.5 | Precision | Non-Word | Real-Word | Broken / 1k | 5080 p50 | 3060 p50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **FlowFix Two-Tower RoBERTa** *(Fine-Tuned)* | `two_tower` | 125M | 488 MB | **94.86%** | **98.7%** | 82.9% | **79.4%** | **0.00** | **9.0 ms** | **10.1 ms** |
| **SmolLM2 135M (Base)** *(Tuned)* | `causal` | 135M | 266 MB | **94.03%** | 97.1% | 88.2% | 69.1% | 2.90 | 28.5 ms | 29.2 ms |
| **FlowFix Two-Tower Ettin-32M** *(Fine-Tuned)* | `two_tower` | **32.5M** | **124 MB** | **93.94%** | **99.1%** | 81.5% | 66.2% | **0.00** | **9.2 ms** | **9.3 ms** |
| **RoBERTa-base** *(Off-the-shelf)* | `mlm` | 125M | 254 MB | 93.53% | 96.3% | **88.6%** | 69.1% | 2.90 | 13.4 ms | 14.6 ms |
| **Ettin Encoder 68M** *(Off-the-shelf)* | `mlm` | 68.5M | 142 MB | 93.42% | 96.6% | 86.7% | 69.1% | 1.94 | 24.9 ms | 25.4 ms |
| **Ettin Encoder 32M** *(Off-the-shelf)* | `mlm` | 32.1M | **70 MB** | 93.32% | 96.3% | 86.7% | 72.1% | 2.90 | 15.3 ms | 16.0 ms |
| **Ettin Encoder 150M** *(Off-the-shelf)* | `mlm` | 150M | 302 MB | 93.31% | 97.4% | 88.2% | 54.4% | **0.00** | 28.1 ms | 37.1 ms |
| **Qwen3.5 0.8B** *(Upper Ref)* | `causal` | 752M | 1,468 MB | 92.90% | 96.6% | 86.3% | 63.2% | 0.97 | 49.6 ms | 65.3 ms |
| **Ettin Encoder 17M** *(Off-the-shelf)* | `mlm` | **16.9M** | **32 MB** | 92.40% | 95.8% | 86.7% | 63.2% | 1.94 | 11.8 ms | 12.5 ms |
| *No-Neural Baseline (SymSpell+QWERTY+Metaphone)* | `heuristic` | 0M | 0 MB | 85.13% | 95.4% | 78.7% | 0.0% | 1.94 | 0.7 ms | 0.7 ms |

See [docs/benchmark-report.md](docs/benchmark-report.md) for all 37 tested models and per-category edit recall.

## Repository Layout

- `engine/` — Python autocorrect engine (`guards.py`, `candidates.py`, `scorers.py`, `two_tower.py`, `corrector.py`, `daemon.py`, `train_two_tower.py`)
- `obsidian-plugin/` — CodeMirror 6 Obsidian plugin (`flowfix`, TypeScript + esbuild, 175 unit/integration tests)
- `benchmark/` — 35-model tiny-LM catalog (`models_catalog.json`), 285-example gold eval suite + realistic QWERTY/phonetic noise generator (`data/`), multi-GPU benchmark harness (`run_benchmarks.py`, `eval_final_showdown.py`, `summarize_results.py`)
- `docs/`
  - [Benchmark Report](docs/benchmark-report.md) — 29 tiny models benchmarked on RTX 5080 (16GB) and RTX 3060 (12GB)
  - [Protocol v1 Spec](docs/protocol.md) — Local HTTP/WS API contract between clients and the FlowFix daemon
  - [Universal macOS & Windows App Analysis](docs/universal-app-analysis.md) — Engineering feasibility, OS APIs, signing/AV constraints, and phased roadmap
- `scripts/start-daemon.ps1` — One-command PowerShell launcher for the local GPU daemon
- `tests/test_daemon_protocol.py` — End-to-end daemon protocol & security middleware test suite

## Quickstart

### 1. Start the Local GPU Daemon

```powershell
# Default (fast tiny GPU model on http://127.0.0.1:8765)
.\scripts\start-daemon.ps1

# Or specify a fine-tuned Two-Tower checkpoint:
.\scripts\start-daemon.ps1 -Model .\checkpoints\flowfix-two-tower-roberta -Arch two_tower -Device cuda:0

# Or run on the secondary GPU (RTX 3060):
.\scripts\start-daemon.ps1 -Model jhu-clsp/ettin-encoder-32m -Arch mlm -Device cuda:1
```

### 2. Obsidian Plugin

The compiled plugin (`main.js`, `manifest.json`, `styles.css`) lives in `obsidian-plugin/`.
To rebuild or run its 175 tests:

```powershell
cd obsidian-plugin
npm install
npm run build
npm test
```

### 3. Run Benchmarks or Fine-Tune

```powershell
# Run multi-GPU benchmark sweep across RTX 5080 (cuda:0) and RTX 3060 (cuda:1)
.venv\Scripts\python.exe benchmark\run_benchmarks.py --skip-existing

# Train a custom Two-Tower Context + Character Ranker
.venv\Scripts\python.exe engine\train_two_tower.py --backbone FacebookAI/roberta-base --output-dir checkpoints\flowfix-two-tower-roberta --device cuda:0

# Run daemon protocol integration tests
.venv\Scripts\python.exe tests\test_daemon_protocol.py
```
