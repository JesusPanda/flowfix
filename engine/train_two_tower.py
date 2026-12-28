"""Train the Two-Tower Context + Character Autocorrect Ranker on the RTX 5080."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.noise_generator import NoiseConfig, NoiseGenerator
from engine.candidates import Candidate, CandidateGenerator, phonetic_key
from engine.two_tower import MAX_WORD_CHARS, TwoTowerRankerModel, encode_word_chars

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def fetch_clean_sentences(num_sentences: int = 8000, seed: int = 42) -> List[str]:
    """Pull diverse clean English sentences (cached locally after first download)."""
    rng = random.Random(seed)
    cache_path = ROOT / "checkpoints" / "train_sentences_cache.txt"
    if cache_path.exists():
        cached = [l.strip() for l in cache_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(cached) >= min(num_sentences, 4000):
            rng.shuffle(cached)
            print(f"Loaded {len(cached)} cached clean sentences from {cache_path}.", flush=True)
            return cached[:num_sentences]

    sentences: List[str] = []

    try:
        from datasets import load_dataset

        # 1. WikiText-103 (clean encyclopedic/academic English)
        print("Streaming clean sentences from wikitext-103-raw-v1...", flush=True)
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
        for row in ds:
            txt = row.get("text", "").strip()
            if not txt or txt.startswith("=") or len(txt) < 40:
                continue
            for s in SENT_SPLIT_RE.split(txt):
                s = re.sub(r"\s+", " ", s).strip()
                s = s.replace(" @-@ ", "-").replace(" @.@ ", ".").replace(" @,@ ", ",")
                words = s.split()
                if 7 <= len(words) <= 32 and sum(c.isalpha() for c in s) > len(s) * 0.72:
                    sentences.append(s)
                    if len(sentences) >= int(num_sentences * 0.55):
                        break
            if len(sentences) >= int(num_sentences * 0.55):
                break
    except Exception as e:
        print(f"Warning: wikitext stream failed ({e})", flush=True)

    try:
        from datasets import load_dataset

        # 2. Conversational / web English (TinyStories / FineWeb-Edu sample)
        print("Streaming casual/web sentences from HuggingFaceFW/fineweb-edu (sample-10BT)...", flush=True)
        ds2 = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        for row in ds2:
            txt = row.get("text", "").strip()
            if len(txt) < 60:
                continue
            for s in SENT_SPLIT_RE.split(txt[:1500]):
                s = re.sub(r"\s+", " ", s).strip()
                words = s.split()
                if 7 <= len(words) <= 32 and sum(c.isalpha() for c in s) > len(s) * 0.72:
                    sentences.append(s)
                    if len(sentences) >= num_sentences:
                        break
            if len(sentences) >= num_sentences:
                break
    except Exception as e:
        print(f"Warning: fineweb-edu stream failed ({e})", flush=True)

    # 3. Also synthesize conversational/first-person student/dev sentences so the model
    # excels at casual notes (like the user's Obsidian & chat writing!)
    casual_templates = [
        "I want to build a {adj} local tool that fixes {noun} automatically while I type fast.",
        "Honestly I think the {adj} approach is to test several {noun} on both GPUs overnight.",
        "When you write really fast you sometimes type {rw} instead of the right word in context.",
        "We should keep the {noun} small so it runs smoothly in the background without using much memory.",
        "My main concern is making sure it does not accidentally change proper names or numbers in my notes.",
        "If the model knows the surrounding sentence it can easily guess what word was actually meant there.",
        "Yesterday I was reading about how modern encoders handle bidirectional context much better than simple rules.",
        "Before we ship the plugin we need to measure how many good words get broken per thousand words.",
        "Let me check whether the cache updates cleanly every time a new word gets added to the paragraph.",
        "Sometimes people press two keys in the wrong order or double a letter when typing at high speed.",
        "Could you explain the difference between a masked language model and a causal language model in simple terms?",
        "After the lecture we reviewed the notes and fixed all the small spelling mistakes before submitting the assignment.",
        "I noticed that phonetic mistakes are way harder for basic spell checkers to catch without a language model.",
        "The best part about running locally is that none of your private notes ever leave your computer.",
        "Once we finish benchmarking all the tiny models we can fine-tune the winner directly on the graphics card.",
    ]
    adjs = ["fast", "tiny", "smart", "clean", "lightweight", "accurate", "simple", "reliable", "private", "modern"]
    nouns = ["models", "typos", "errors", "sentences", "plugins", "scripts", "benchmarks", "notes", "words", "encoders"]
    rws = ["world", "know", "here", "thing", "form", "their", "then", "quiet", "lose", "weather"]
    for _ in range(min(1500, max(400, num_sentences // 5))):
        t = rng.choice(casual_templates)
        sentences.append(t.format(adj=rng.choice(adjs), noun=rng.choice(nouns), rw=rng.choice(rws)))

    rng.shuffle(sentences)
    if len(sentences) >= 2000:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text("\n".join(sentences), encoding="utf-8")
    print(f"Collected {len(sentences)} clean base sentences.", flush=True)
    return sentences


def build_training_examples(
    sentences: List[str],
    cand_gen: CandidateGenerator,
    max_examples: int = 28_000,
    max_candidates: int = 12,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Build balanced training examples: non-word typos, real-word swaps, dirty context, AND clean keeps!"""
    rng = random.Random(seed)
    ng = NoiseGenerator(
        NoiseConfig(
            seed=seed,
            word_noise_rate=0.20,
            clean_sentence_prob=0.25,
            weight_qwerty=0.24,
            weight_transpose=0.16,
            weight_delete=0.14,
            weight_double=0.10,
            weight_phonetic=0.12,
            weight_real_word=0.24,
            second_edit_prob=0.22,
        )
    )
    examples: List[Dict[str, Any]] = []

    raw_pairs = ng.generate_edit_pairs(sentences, context_window=12)
    rng.shuffle(raw_pairs)
    for ep in raw_pairs:
        if len(examples) >= max_examples:
            break
        ctx_before = ep.context_before
        ctx_after = ep.context_after
        noisy_w = ep.noisy_word.strip(".,;:!?\"'()[]{}")
        target_w = ep.target_word.strip(".,;:!?\"'()[]{}")
        is_changed = ep.is_changed and (noisy_w.lower() != target_w.lower())

        # Keep ALL changed examples + sample ~30% of unchanged valid words (hard negatives & calibration!)
        if not is_changed and rng.random() > 0.30:
            continue
        if not noisy_w or not target_w or len(noisy_w) < 2:
            continue
        if any(ch.isdigit() for ch in noisy_w) or not noisy_w.replace("'", "").replace("-", "").isalpha():
            continue

        is_known, cands = cand_gen.generate(
            noisy_w,
            max_candidates=max_candidates,
            include_real_word_neighbors=True,
        )
        target_low = target_w.lower()
        target_idx = -1
        for i, c in enumerate(cands):
            if c.word == target_low:
                target_idx = i
                break

        if target_idx == -1:
            if not is_changed:
                continue
            pk_n = phonetic_key(noisy_w.lower())
            pk_t = phonetic_key(target_low)
            p_match = bool(pk_n and pk_t and pk_n == pk_t)
            ch_lp, w_dist = cand_gen._channel_logp(noisy_w.lower(), target_low, is_known, p_match)
            f_lp = cand_gen._freq_logp(target_low)
            gold_cand = Candidate(
                word=target_low,
                channel_logp=ch_lp,
                freq_logp=f_lp,
                edit_dist=w_dist,
                phonetic_match=p_match,
                is_original=False,
                source="gold_injected",
            )
            if len(cands) >= max_candidates:
                cands[-1] = gold_cand
            else:
                cands.append(gold_cand)
            target_idx = len(cands) - 1

        if len(cands) < 2:
            continue

        examples.append(
            {
                "before": ctx_before[-240:],
                "noisy": noisy_w,
                "after": ctx_after[:240],
                "is_known": is_known,
                "is_changed": is_changed,
                "target_idx": target_idx,
                "cands": [
                    (c.word, c.channel_logp, c.freq_logp, c.edit_dist, float(c.phonetic_match), float(c.is_original))
                    for c in cands
                ],
            }
        )

    rng.shuffle(examples)
    n_chg = sum(1 for e in examples if e["is_changed"])
    n_rw = sum(1 for e in examples if e["is_changed"] and e["is_known"])
    n_keep = len(examples) - n_chg
    print(
        f"Built {len(examples)} training examples: "
        f"{n_chg - n_rw} non-word, {n_rw} real-word, {n_keep} clean-keep.",
        flush=True,
    )
    return examples


class RankerDataset(Dataset):
    def __init__(self, examples: List[Dict[str, Any]]) -> None:
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.examples[idx]


def make_collate_fn(tokenizer, max_candidates: int = 12):
    mask_token = tokenizer.mask_token or "<mask>"
    mask_token_id = tokenizer.mask_token_id
    sample_sp = tokenizer.encode(" hello", add_special_tokens=False)
    sample_ns = tokenizer.encode("hello", add_special_tokens=False)
    uses_space_prefix = (sample_sp != sample_ns) and len(sample_sp) == 1
    tok_cache: Dict[str, List[int]] = {}

    def get_tok_ids(word: str, need_space: bool) -> List[int]:
        key = f"{' ' if need_space else ''}{word}"
        ids = tok_cache.get(key)
        if ids is None:
            ids = tokenizer.encode(key, add_special_tokens=False) or tokenizer.encode(word, add_special_tokens=False)
            tok_cache[key] = ids
        return ids

    def collate(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        texts = []
        need_spaces = []
        for ex in batch:
            left = ex["before"].rstrip(" ")
            right = ex["after"].lstrip(" ")
            ns = uses_space_prefix and (len(left) > 0 and not left.endswith(("\n", "(", "[", '"', "'")))
            sep_l = " " if (left and not left.endswith(("\n", "(", "[", '"', "'"))) else ""
            sep_r = " " if (right and right[0] not in ".,;:!?)]}'\"") else ""
            texts.append(f"{left}{sep_l}{mask_token}{sep_r}{right}")
            need_spaces.append(ns)

        enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=160)
        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]

        bsz = len(batch)
        mask_positions = torch.zeros(bsz, dtype=torch.long)
        for i in range(bsz):
            pos = (input_ids[i] == mask_token_id).nonzero(as_tuple=True)[0]
            mask_positions[i] = pos[0] if len(pos) > 0 else 0

        K = max(len(ex["cands"]) for ex in batch)
        typed_chars = torch.zeros((bsz, MAX_WORD_CHARS), dtype=torch.long)
        cand_chars = torch.zeros((bsz, K, MAX_WORD_CHARS), dtype=torch.long)
        cand_tok_id = torch.zeros((bsz, K), dtype=torch.long)
        cand_extra_subwords = torch.zeros((bsz, K), dtype=torch.float32)
        cand_ch = torch.full((bsz, K), -30.0, dtype=torch.float32)
        cand_fr = torch.full((bsz, K), -15.0, dtype=torch.float32)
        cand_ed = torch.zeros((bsz, K), dtype=torch.float32)
        cand_ph = torch.zeros((bsz, K), dtype=torch.float32)
        cand_or = torch.zeros((bsz, K), dtype=torch.float32)
        cand_kn = torch.zeros((bsz, K), dtype=torch.float32)
        cand_mask = torch.zeros((bsz, K), dtype=torch.bool)
        targets = torch.zeros(bsz, dtype=torch.long)
        weights = torch.ones(bsz, dtype=torch.float32)

        for i, ex in enumerate(batch):
            typed_chars[i] = torch.tensor(encode_word_chars(ex["noisy"]), dtype=torch.long)
            targets[i] = ex["target_idx"]
            # Asymmetric precision weighting: penalize false edits on clean words 2.2x harder,
            # and boost real-word error examples 1.6x so it nails world/word, know/now!
            if not ex["is_changed"]:
                weights[i] = 2.2
            elif ex["is_known"]:
                weights[i] = 1.6
            else:
                weights[i] = 1.0

            ns = need_spaces[i]
            kn_val = 1.0 if ex["is_known"] else 0.0
            for j, (w, ch_lp, f_lp, ed, ph, is_orig) in enumerate(ex["cands"]):
                cand_chars[i, j] = torch.tensor(encode_word_chars(w), dtype=torch.long)
                tids = get_tok_ids(w, ns)
                cand_tok_id[i, j] = tids[0] if tids else 0
                cand_extra_subwords[i, j] = float(max(0, len(tids) - 1))
                cand_ch[i, j] = ch_lp
                cand_fr[i, j] = f_lp
                cand_ed[i, j] = ed
                cand_ph[i, j] = ph
                cand_or[i, j] = is_orig
                cand_kn[i, j] = kn_val
                cand_mask[i, j] = True

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "mask_positions": mask_positions,
            "typed_chars": typed_chars,
            "cand_chars": cand_chars,
            "cand_tok_id": cand_tok_id,
            "cand_extra_subwords": cand_extra_subwords,
            "cand_ch": cand_ch,
            "cand_fr": cand_fr,
            "cand_ed": cand_ed,
            "cand_ph": cand_ph,
            "cand_or": cand_or,
            "cand_kn": cand_kn,
            "cand_mask": cand_mask,
            "targets": targets,
            "weights": weights,
        }

    return collate


def train(args: argparse.Namespace) -> None:
    device = args.device
    torch.manual_seed(args.seed)
    t_start = time.perf_counter()

    cand_gen = CandidateGenerator(max_symspell_dist=2)
    sentences = fetch_clean_sentences(num_sentences=args.num_sentences, seed=args.seed)
    examples = build_training_examples(
        sentences,
        cand_gen,
        max_examples=args.max_examples,
        max_candidates=args.max_candidates,
        seed=args.seed,
    )

    val_size = max(500, int(len(examples) * 0.05))
    val_ex = examples[:val_size]
    train_ex = examples[val_size:]

    tokenizer = AutoTokenizer.from_pretrained(args.backbone, trust_remote_code=True)
    model = TwoTowerRankerModel(
        backbone_id=args.backbone,
        proj_dim=args.proj_dim,
        trust_remote_code=True,
        dtype=torch.float32,
    ).to(device)

    collate = make_collate_fn(tokenizer, max_candidates=args.max_candidates)
    train_loader = DataLoader(train_ex, batch_size=args.batch_size, shuffle=True, collate_fn=collate, num_workers=0)
    val_loader = DataLoader(val_ex, batch_size=args.batch_size, shuffle=False, collate_fn=collate, num_workers=0)

    # Differential learning rates: gentle on pretrained Ettin backbone, faster on new CharEncoder + FusionHead
    backbone_params = list(model.backbone.parameters())
    head_params = [
        p for n, p in model.named_parameters() if not n.startswith("backbone.")
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.backbone_lr, "weight_decay": 0.01},
            {"params": head_params, "lr": args.head_lr, "weight_decay": 0.01},
        ]
    )
    total_steps = len(train_loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(50, int(total_steps * 0.08)),
        num_training_steps=total_steps,
    )

    best_val_loss = float("inf")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Training TwoTowerRanker ({args.backbone}) on {device}: "
        f"{len(train_ex)} train, {len(val_ex)} val, {args.epochs} epochs, {total_steps} steps.",
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        e_t0 = time.perf_counter()

        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                ctx_vec, mask_lp = model.encode_context(
                    batch["input_ids"], batch["attention_mask"], batch["mask_positions"]
                )
                # Gather candidate MLM log-probs
                cand_mlm_lp = mask_lp.gather(1, batch["cand_tok_id"]) - 0.6 * batch["cand_extra_subwords"]
                # Original candidate MLM log-prob (index 0 is always original)
                orig_mlm = cand_mlm_lp[:, 0:1]
                cand_mlm_delta = cand_mlm_lp - orig_mlm

                logits = model.score_batch(
                    ctx_vec,
                    batch["typed_chars"],
                    batch["cand_chars"],
                    cand_mlm_lp,
                    batch["cand_ch"],
                    batch["cand_fr"],
                    batch["cand_ed"],
                    batch["cand_ph"],
                    batch["cand_or"],
                    batch["cand_kn"],
                    cand_mlm_delta,
                )
                logits = logits.masked_fill(~batch["cand_mask"], -1e4)
                per_ex_loss = F.cross_entropy(logits, batch["targets"], reduction="none")
                loss = (per_ex_loss * batch["weights"]).mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.item())
            n_batches += 1
            if step % 150 == 0 or step == len(train_loader):
                print(
                    f"  Epoch {epoch}/{args.epochs} step {step}/{len(train_loader)} "
                    f"train_loss={running_loss / n_batches:.4f} ({time.perf_counter() - e_t0:.1f}s)",
                    flush=True,
                )

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        val_fp = 0
        val_clean_total = 0
        with torch.inference_mode():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                    ctx_vec, mask_lp = model.encode_context(
                        batch["input_ids"], batch["attention_mask"], batch["mask_positions"]
                    )
                    cand_mlm_lp = mask_lp.gather(1, batch["cand_tok_id"]) - 0.6 * batch["cand_extra_subwords"]
                    orig_mlm = cand_mlm_lp[:, 0:1]
                    logits = model.score_batch(
                        ctx_vec,
                        batch["typed_chars"],
                        batch["cand_chars"],
                        cand_mlm_lp,
                        batch["cand_ch"],
                        batch["cand_fr"],
                        batch["cand_ed"],
                        batch["cand_ph"],
                        batch["cand_or"],
                        batch["cand_kn"],
                        cand_mlm_lp - orig_mlm,
                    )
                    logits = logits.masked_fill(~batch["cand_mask"], -1e4)
                    vloss = F.cross_entropy(logits, batch["targets"]).item()

                val_loss += vloss * batch["targets"].size(0)
                preds = logits.argmax(dim=-1)
                val_correct += int((preds == batch["targets"]).sum().item())
                val_total += batch["targets"].size(0)
                # Track false edits on clean-keep items (where target == 0)
                is_clean_target = batch["targets"] == 0
                val_clean_total += int(is_clean_target.sum().item())
                val_fp += int(((preds != 0) & is_clean_target).sum().item())

        avg_vloss = val_loss / max(1, val_total)
        val_acc = val_correct / max(1, val_total) * 100.0
        val_fpr = val_fp / max(1, val_clean_total) * 100.0
        print(
            f"==> Epoch {epoch} VAL: loss={avg_vloss:.4f} | acc={val_acc:.2f}% | "
            f"clean_false_edit_rate={val_fpr:.2f}%",
            flush=True,
        )

        if avg_vloss < best_val_loss:
            best_val_loss = avg_vloss
            torch.save(model.state_dict(), out_dir / "two_tower_weights.pt")
            model.backbone.config.save_pretrained(str(out_dir))
            tokenizer.save_pretrained(str(out_dir))
            (out_dir / "ranker_config.json").write_text(
                json.dumps(
                    {
                        "backbone_id": args.backbone,
                        "proj_dim": args.proj_dim,
                        "best_val_loss": round(best_val_loss, 4),
                        "val_acc": round(val_acc, 2),
                        "val_clean_fpr": round(val_fpr, 2),
                        "train_examples": len(train_ex),
                        "epochs": args.epochs,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"    Saved best checkpoint to {out_dir}", flush=True)

    print(f"Finished training in {time.perf_counter() - t_start:.1f}s.", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", default="jhu-clsp/ettin-encoder-32m")
    p.add_argument("--output-dir", default=str(ROOT / "checkpoints" / "flowfix-two-tower-ettin32m"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num-sentences", type=int, default=8000)
    p.add_argument("--max-examples", type=int, default=28000)
    p.add_argument("--max-candidates", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--backbone-lr", type=float, default=3e-5)
    p.add_argument("--head-lr", type=float, default=3e-4)
    p.add_argument("--proj-dim", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    train(p.parse_args())


if __name__ == "__main__":
    main()
