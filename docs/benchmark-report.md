# FlowFix Multi-GPU Tiny Model Benchmark Report

## FlowFix v2 Production Lineup (Current)

FlowFix v2 upgrades both the engine and all three model tiers with:
- **Inference & Runtime**: sliced-before-`lm_head` encoder execution, unified single-pass 1-mask + multi-mask forward, 24 shared-pool Windows-native `torch.cuda.CUDAGraph` buckets, Rust `backend_tokenizer` fast path, C++ `_FastOSA` + LRU candidate caching, and `gc.freeze()` stall elimination.
- **Compression**: deduplicated per-channel INT8 weight-only `.safetensors` (eliminating tied-embedding double serialization, **3–4.5× smaller on disk** with lossless dequantization to BF16 at load).
- **Training & Architecture**: exact train-vs-inference alignment (`multi_mask_exp=0.90`, multi-subword-only OOV clamping), KL-to-frozen-base anti-forgetting anchor (`0.35`), teacher-filtered multi-teacher distillation (`ModernBERT-large` 395M + `LFM2.5-350M`), noisy-in-place `SpellEttin-68M` backbone for the Large tier, US/modern vocabulary supplement (`engine/extra_words.txt`), generalized run-on splitting, and sentence-level adjacent-word merging (`correct_text()`).

| Tier | CLI Flag | Checkpoint / Backbone | Params | Disk (INT8) | VRAM | F0.5 (per-word / `correct_text`) | Precision | Non-Word | Real-Word | Broken / 1k | Latency E2E p50 (5080 / 3060 / CPU) | 5-Word Batch p50 (5080 / 3060) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Small** *(low-RAM / CPU)* | `--tier small` | `flowfix-two-tower-ettin17m` (`ettin-encoder-17m`) | 17.3M | **20.3 MB** | **52 MB** | **95.62%** / **95.71%** | **98.4%** | 89.6% / 90.0% | 75.0% | **0.00** | **1.22 ms / 1.25 ms / 10.3 ms** | **1.10 ms / 1.81 ms** |
| **Medium** *(default, recommended)* | `--tier medium` | `flowfix-two-tower-ettin32m` (`ettin-encoder-32m`) | 32.5M | **34.9 MB** | **81 MB** | **95.90%** / **96.08%** | **98.4%** | 91.0% / 91.9% | 75.0% | **0.00** | **1.29 ms / 1.56 ms / 15.7 ms** | **2.13 ms / 2.75 ms** |
| **Large** *(max accuracy)* | `--tier large` | `flowfix-two-tower-ettin68m` (`SpellEttin-68M`) | 68.9M | **69.8 MB** | **152 MB** | **96.26%** / **96.44%** | **98.4%** | 92.4% / 93.4% | **76.5%** | **0.00** | **2.18 ms / 2.42 ms / 26.0 ms** | **3.28 ms / 5.94 ms** |

> *Note on scoring*: The first F0.5 / Non-Word number uses the exact literal v0.1.0 per-word evaluator (directly comparable to the historical table below and matching daemon `/correct` & `/correct-batch` per-token behavior, including run-on splits such as `alot -> a lot` and `ofthe -> of the`). The second number credits sentence-level adjacent-word merges (`to gether -> together`) performed by `FlowFixEngine.correct_text()`. Margins were calibrated strictly on a disjoint held-out validation suite (`val_suite_v5.jsonl`) with zero tuning on the 285-sentence gold suite.

### FlowFix v2 Edit Recall Breakdown

| Tier | 1-Edit | 2-Edit | 3-Edit | Phonetic | Real-Word | User Real-Word | Dirty Context | Split/Merge (per-word / merge) | Broken / 1k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Small (17M v2)** | 96.1% | 90.7% | 81.2% | 84.4% | 75.0% | 75.0% | 89.1% | 64.7% / 70.6% | **0.00** (0/1,033) |
| **Medium (32M v2)** | 97.1% | 93.0% | 81.2% | 87.5% | 75.0% | 83.3% | 88.1% | 64.7% / 76.5% | **0.00** (0/1,033) |
| **Large (68M SpellEttin v2)** | **98.1%** | **93.0%** | **81.2%** | **93.8%** | **76.5%** | **83.3%** | **90.1%** | **64.7% / 76.5%** | **0.00** (0/1,033) |

---

## Historical v0.1.0 Baseline (37-Model Sweep)

After testing 37 off-the-shelf and fine-tuned configurations (11M–800M params), v0.1.0 originally shipped this 3-tier baseline:

| Tier | CLI Flag | Checkpoint / Backbone | Params | VRAM | F0.5 | Precision | Non-Word | Real-Word | Broken / 1k | Latency (5080 / 3060) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Small** *(v0.1.0)* | `--tier small` | `flowfix-two-tower-ettin17m` (`ettin-encoder-17m`) | 17.3M | 67 MB | 92.48% | 99.0% | 79.2% | 54.4% | 0.97 | ~7.6 ms (3060) |
| **Medium** *(v0.1.0)* | `--tier medium` | `flowfix-two-tower-ettin32m` (`ettin-encoder-32m`) | 32.5M | 124 MB | 93.94% | 99.1% | 81.5% | 66.2% | 0.00 | 9.2 ms / 9.3 ms |
| **Large** *(v0.1.0)* | `--tier large` | `flowfix-two-tower-roberta` (`roberta-base`) | 125.2M | 488 MB | 94.86% | 98.7% | 82.9% | 79.4% | 0.00 | 9.0 ms / 10.1 ms |

---

Evaluated on a 285-sentence gold suite (**279 labeled edits** across 1/2/3-edit typos, phonetic slips, real-word context errors, clustered dirty context, split/merge, and real fast-typing sentences + **100 clean preservation examples / 1,033 clean words** covering proper names, numbers/dates, tech jargon, slang, and prose).

- **Primary GPU:** NVIDIA GeForce RTX 5080 (16 GB, CUDA 12.8 / PyTorch 2.11)
- **Secondary GPU:** NVIDIA GeForce RTX 3060 (12 GB, CUDA 12.8 / PyTorch 2.11)
- **Key metric:** `F0.5` (weights precision 2x over recall) and `Broken/1k` (good words wrongly altered per 1,000 clean words — lower is strictly better).

## Leaderboard (Sorted by F0.5)

| Rank | Model | Arch | Params | VRAM (MB) | F0.5 | Prec | Non-Word | Real-Word | User Real | Broken / 1k | 5080 p50 (p95) | 3060 p50 (p95) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **FlowFix Two-Tower RoBERTa-base (Fine-Tuned)** (`two-tower-roberta`) | `two_tower` | 125.2M | 488 | **94.86%** | 98.7% | 82.9% | 79.4% | 69.4% | **0.00** | 9.0ms (10.8) | 10.1ms (12.2) |
| 2 | **SmolLM2 135M (Base) (Tuned Engine v2)** (`smollm2-135m-tuned`) | `causal` | 134.5M | 266 | **94.03%** | 97.1% | 88.2% | 69.1% | 72.2% | **2.90** | 28.5ms (32.1) | 29.2ms (43.4) |
| 3 | **FlowFix Two-Tower Ettin-32M (Fine-Tuned)** (`two-tower-ettin32m`) | `two_tower` | 32.5M | 124 | **93.94%** | 99.1% | 81.5% | 66.2% | 66.7% | **0.00** | 9.2ms (11.1) | 9.3ms (11.7) |
| 4 | **SmolLM2 135M (Base)** (`smollm2-135m`) | `causal` | 134.5M | 266 | **93.83%** | 97.4% | 89.1% | 58.8% | 75.0% | **1.94** | 29.0ms (32.5) | 29.4ms (34.1) |
| 5 | **RoBERTa-base** (`roberta-base`) | `mlm` | 124.7M | 254 | **93.53%** | 96.3% | 88.6% | 69.1% | 77.8% | **2.90** | 13.4ms (19.6) | 14.6ms (20.7) |
| 6 | **Ettin Encoder 68M** (`ettin-encoder-68m`) | `mlm` | 68.5M | 142 | **93.42%** | 96.6% | 86.7% | 69.1% | 75.0% | **1.94** | 24.9ms (36.5) | 25.4ms (37.8) |
| 7 | **Ettin Encoder 32M** (`ettin-encoder-32m`) | `mlm` | 32.1M | 70 | **93.32%** | 96.3% | 86.7% | 72.1% | 75.0% | **2.90** | 15.3ms (22.6) | 16.0ms (23.8) |
| 8 | **Ettin Encoder 150M** (`ettin-encoder-150m`) | `mlm` | 149.7M | 302 | **93.31%** | 97.4% | 88.2% | 54.4% | 75.0% | **0.00** | 28.1ms (42.1) | 37.1ms (47.2) |
| 9 | **ModernBERT-base** (`modernbert-base`) | `mlm` | 149.7M | 302 | **93.21%** | 97.0% | 87.7% | 58.8% | 75.0% | **0.97** | 38.5ms (68.0) | 29.5ms (42.7) |
| 10 | **Ettin Encoder 68M (Tuned Engine v2)** (`ettin-encoder-68m-tuned`) | `mlm` | 68.5M | 142 | **93.03%** | 95.5% | 85.8% | 79.4% | 69.4% | **1.94** | 25.1ms (37.0) | 25.7ms (37.6) |
| 11 | **Ettin Encoder 32M (Tuned Engine v2)** (`ettin-encoder-32m-tuned`) | `mlm` | 32.1M | 70 | **93.03%** | 95.5% | 86.7% | 76.5% | 72.2% | **3.87** | 15.1ms (21.7) | 21.6ms (34.7) |
| 12 | **GPT-2 (124M)** (`gpt2`) | `causal` | 124.4M | 253 | **92.99%** | 97.0% | 86.7% | 58.8% | 69.4% | **1.94** | 9.7ms (12.5) | 10.3ms (13.6) |
| 13 | **RoBERTa-base (Tuned Engine v2)** (`roberta-base-tuned`) | `mlm` | 124.7M | 254 | **92.94%** | 95.2% | 87.7% | 76.5% | 75.0% | **2.90** | 14.3ms (20.5) | 14.9ms (21.0) |
| 14 | **Qwen3.5 0.8B (Base, Upper Ref)** (`qwen3.5-0.8b-base`) | `causal` | 752.4M | 1468 | **92.90%** | 96.6% | 86.3% | 63.2% | 72.2% | **0.97** | 49.6ms (54.3) | 65.3ms (97.2) |
| 15 | **Qwen3 0.6B (Base, Upper Ref)** (`qwen3-0.6b-base`) | `causal` | 596.0M | 1146 | **92.70%** | 96.2% | 88.6% | 57.4% | 69.4% | **2.90** | 34.9ms (38.4) | 36.8ms (43.5) |
| 16 | **SmolLM2 360M (Base)** (`smollm2-360m`) | `causal` | 361.8M | 713 | **92.47%** | 96.5% | 87.2% | 54.4% | 66.7% | **1.94** | 30.6ms (34.9) | 31.6ms (36.2) |
| 17 | **Ettin Encoder 17M** (`ettin-encoder-17m`) | `mlm` | 16.9M | 32 | **92.40%** | 95.8% | 86.7% | 63.2% | 72.2% | **1.94** | 11.8ms (17.4) | 12.5ms (17.6) |
| 18 | **Liquid LFM2.5 350M** (`lfm2.5-350m`) | `causal` | 354.5M | 686 | **92.34%** | 94.7% | 84.8% | 80.9% | 63.9% | **2.90** | 16.7ms (19.5) | 17.9ms (21.6) |
| 19 | **DistilBERT Base Uncased** (`distilbert-base-uncased`) | `mlm` | 67.0M | 140 | **91.44%** | 95.2% | 84.8% | 60.3% | 69.4% | **3.87** | 9.0ms (11.8) | 9.4ms (11.8) |
| 20 | **Ettin Encoder 17M (Tuned Engine v2)** (`ettin-encoder-17m-tuned`) | `mlm` | 16.9M | 41 | **91.39%** | 94.5% | 84.4% | 69.1% | 61.1% | **4.84** | 11.8ms (16.6) | 12.4ms (17.1) |
| 21 | **IBM Granite 4.0-H 350M (Instruct, Hybrid Mamba-2)** (`granite-4.0-h-350m`) | `causal` | 340.3M | 673 | **91.37%** | 96.0% | 87.7% | 42.6% | 63.9% | **2.90** | 133.7ms (213.4) | 333.1ms (565.0) |
| 22 | **Ettin Decoder 68M** (`ettin-decoder-68m`) | `causal` | 68.5M | 140 | **91.36%** | 94.9% | 86.3% | 58.8% | 72.2% | **3.87** | 17.4ms (20.0) | 18.6ms (26.3) |
| 23 | **IBM Granite 4.0-H 350M (Base, Hybrid Mamba-2)** (`granite-4.0-h-350m-base`) | `causal` | 340.3M | 673 | **91.33%** | 95.2% | 87.7% | 50.0% | 72.2% | **1.94** | 128.2ms (213.0) | 333.5ms (565.0) |
| 24 | **ELECTRA-small Generator** (`electra-small-generator`) | `mlm` | 13.6M | 35 | **90.80%** | 93.8% | 86.3% | 63.2% | 80.6% | **5.81** | 15.2ms (19.9) | 16.9ms (22.9) |
| 25 | **BERT-Mini** (`bert-mini`) | `mlm` | 11.2M | 30 | **90.49%** | 94.3% | 82.5% | 63.2% | 66.7% | **4.84** | 7.6ms (10.1) | 8.9ms (14.8) |
| 26 | **Ettin Decoder 17M** (`ettin-decoder-17m`) | `causal` | 16.9M | 41 | **90.45%** | 94.7% | 84.4% | 52.9% | 61.1% | **2.90** | 9.0ms (11.9) | 10.4ms (20.0) |
| 27 | **Liquid LFM2.5 350M (Tuned Engine v2)** (`lfm2.5-350m-tuned`) | `causal` | 354.5M | 686 | **90.39%** | 91.9% | 85.3% | 83.8% | 66.7% | **7.74** | 17.4ms (26.1) | 17.7ms (21.5) |
| 28 | **ALBERT-base-v2** (`albert-base-v2`) | `mlm` | 11.2M | 31 | **90.38%** | 94.3% | 80.6% | 67.7% | 75.0% | **3.87** | 20.0ms (23.3) | 20.4ms (23.2) |
| 29 | **Liquid LFM2 350M** (`lfm2-350m`) | `causal` | 354.5M | 686 | **90.28%** | 93.3% | 84.8% | 64.7% | 61.1% | **3.87** | 16.5ms (19.4) | 17.8ms (21.9) |
| 30 | **T5-small Spoken Typo** (`t5-small-spoken-typo`) | `seq2seq` | 60.5M | 125 | **89.44%** | 97.4% | 86.3% | 8.8% | 58.3% | **1.94** | 16.8ms (19.7) | 18.1ms (21.2) |
| 31 | **Ettin Decoder 150M** (`ettin-decoder-150m`) | `causal` | 149.7M | 304 | **89.24%** | 92.4% | 87.2% | 51.5% | 72.2% | **4.84** | 19.0ms (22.0) | 19.4ms (22.6) |
| 32 | **IBM Granite 4.0 350M (Base, Dense)** (`granite-4.0-350m-base`) | `causal` | 352.4M | 681 | **89.13%** | 92.4% | 87.2% | 50.0% | 63.9% | **4.84** | 28.0ms (31.2) | 30.0ms (35.2) |
| 33 | **Ettin Decoder 32M** (`ettin-decoder-32m`) | `causal` | 32.1M | 70 | **88.99%** | 93.7% | 86.3% | 36.8% | 58.3% | **4.84** | 12.6ms (19.6) | 11.8ms (14.6) |
| 34 | **Oliverguhr English Spelling Correction (Base)** (`spelling-correction-english-base`) | `seq2seq` | 139.4M | 282 | **87.79%** | 97.8% | 82.0% | 1.5% | 55.6% | **0.97** | 12.6ms (17.6) | 12.6ms (16.0) |
| 35 | **Pszemraj Grammar Synthesis Small** (`grammar-synthesis-small`) | `seq2seq` | 77.0M | 157 | **87.54%** | 96.7% | 80.6% | 10.3% | 58.3% | **1.94** | 21.2ms (24.3) | 22.4ms (25.6) |
| 36 | **AventIQ T5-small Grammar Correction** (`t5-small-grammar-correction`) | `seq2seq` | 60.5M | 125 | **85.51%** | 96.5% | 77.7% | 0.0% | 55.6% | **1.94** | 16.6ms (20.0) | 17.9ms (21.5) |
| 37 | **Baseline (SymSpell + QWERTY + Metaphone, No Neural)** (`baseline-symspell-phonetic`) | `heuristic` | 0.0M | 0 | **85.13%** | 95.4% | 78.7% | 0.0% | 50.0% | **1.94** | 0.7ms (2.4) | 0.7ms (2.4) |

## Edit Recall Breakdown (Top 10 Models)

| Model | 1-Edit | 2-Edit | 3-Edit | Phonetic | Real-Word | Split/Merge | Broken: Names / Num / Tech / Slang / Prose |
|---|---:|---:|---:|---:|---:|---:|---|
| FlowFix Two-Tower RoBERTa-base (Fine-Tuned) | 88.3% | 90.7% | 75.0% | 90.6% | 79.4% | 23.5% | 0 / 0 / 0 / 0 / 0 |
| SmolLM2 135M (Base) (Tuned Engine v2) | 91.3% | 93.0% | 81.2% | 90.6% | 69.1% | 58.8% | 0 / 2 / 0 / 1 / 0 |
| FlowFix Two-Tower Ettin-32M (Fine-Tuned) | 91.3% | 88.4% | 75.0% | 81.2% | 66.2% | 11.8% | 0 / 0 / 0 / 0 / 0 |
| SmolLM2 135M (Base) | 95.1% | 93.0% | 81.2% | 84.4% | 58.8% | 58.8% | 0 / 2 / 0 / 0 / 0 |
| RoBERTa-base | 95.1% | 90.7% | 81.2% | 87.5% | 69.1% | 52.9% | 1 / 2 / 0 / 0 / 0 |
| Ettin Encoder 68M | 95.1% | 93.0% | 81.2% | 81.2% | 69.1% | 35.3% | 1 / 1 / 0 / 0 / 0 |
| Ettin Encoder 32M | 95.1% | 90.7% | 81.2% | 84.4% | 72.1% | 35.3% | 1 / 1 / 0 / 1 / 0 |
| Ettin Encoder 150M | 96.1% | 93.0% | 81.2% | 84.4% | 54.4% | 41.2% | 0 / 0 / 0 / 0 / 0 |
| ModernBERT-base | 95.1% | 93.0% | 81.2% | 84.4% | 58.8% | 41.2% | 0 / 1 / 0 / 0 / 0 |
| Ettin Encoder 68M (Tuned Engine v2) | 92.2% | 93.0% | 81.2% | 84.4% | 79.4% | 35.3% | 1 / 1 / 0 / 0 / 0 |

## Models Skipped / Incompatible in Current Environment

- `bert-tiny` (`prajjwal1/bert-tiny`, 4.4M): ValueError: Couldn't instantiate the backend tokenizer from one of: 
- `bert-small` (`prajjwal1/bert-small`, 29M): ValueError: Couldn't instantiate the backend tokenizer from one of: 
- `neobert` (`chandar-lab/NeoBERT`, 250M): ImportError: This modeling file requires the following packages that were not found in your environment: xformers. Run `pip install xformers
- `eurobert-210m` (`EuroBERT/EuroBERT-210m`, 210M): KeyError: 'default'
