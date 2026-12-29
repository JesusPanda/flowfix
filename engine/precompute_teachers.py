"""Offline Multi-Teacher Candidate Scoring for Knowledge Distillation (Step C).

Computes high-accuracy ensemble soft scores over every training example's candidates using:
  1. Strong Bidirectional MLM Teacher (e.g. FacebookAI/roberta-large or answerdotai/ModernBERT-large)
     - Exact 1-mask + batched multi-mask scoring sum(logp)/(tok_len**0.65)
     - OOV unknown non-word original clamped to -14.0
  2. Strong Causal LM Teacher (e.g. LiquidAI/LFM2.5-350M or Qwen/Qwen3-0.6B or Qwen/Qwen3-1.7B)
     - Exact full-sequence log P(cand + right_lookahead | left) via batched prefix+continuation scoring!
     - Causal LMs naturally excel on multi-token contractions ("don't", "it's") & split/merge ("a lot", "in the")
       without any subword-length bias!

Outputs a compact .pt file of ensemble scores:
  teacher_score(c) = w_mlm * mlm_lp(c) + w_causal * causal_lp(c) + w_channel * channel_lp(c) + w_freq * freq_lp(c)
aligned 1-to-1 with the cached training examples JSONL!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.scorers import free_gpu_memory


@torch.inference_mode()
def score_with_mlm_teacher(
    examples: List[Dict[str, Any]],
    model_id: str,
    device: str = "cuda:0",
    batch_size: int = 96,
) -> List[List[float]]:
    """Score all candidates with a strong bidirectional MLM teacher (exact 1-mask + multi-mask)."""
    print(f"\n[MLM Teacher] Loading {model_id} on {device} (bf16)...", flush=True)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForMaskedLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
        trust_remote_code=True,
        use_kernels=False,
    ).to(device).eval()

    mask_id = tok.mask_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    bos_ids = [tok.cls_token_id] if tok.cls_token_id is not None else ([tok.bos_token_id] if tok.bos_token_id is not None else [])
    eos_ids = [tok.sep_token_id] if tok.sep_token_id is not None else ([tok.eos_token_id] if tok.eos_token_id is not None else [])
    sp = tok.encode(" the", add_special_tokens=False)
    ns_s = tok.encode("the", add_special_tokens=False)
    uses_space_prefix = (sp != ns_s) and len(sp) == 1
    tok_cache: Dict[str, List[int]] = {}

    def get_ids(word: str, need_space: bool) -> List[int]:
        key = f"{' ' if need_space else ''}{word}"
        ids = tok_cache.get(key)
        if ids is None:
            ids = tok.encode(key, add_special_tokens=False) or tok.encode(word, add_special_tokens=False)
            tok_cache[key] = ids
        return ids

    n_ex = len(examples)
    all_scores: List[List[float]] = [[] for _ in range(n_ex)]
    print(f"[MLM Teacher] Scoring {n_ex} examples (bs={batch_size}, length-sorted)...", flush=True)

    # Sort indices by approximate text length so batches have minimal padding (~2x faster!)
    order = sorted(range(n_ex), key=lambda i: len(examples[i]["before"]) + len(examples[i]["after"]))

    for start in range(0, n_ex, batch_size):
        batch_indices = order[start : start + batch_size]
        chunk = [examples[i] for i in batch_indices]
        bsz = len(chunk)
        seqs_1: List[List[int]] = []
        spos_1: List[int] = []
        mm_seqs: List[List[int]] = []
        mm_spos: List[int] = []
        mm_items: List[Tuple[int, int, int, int, List[int]]] = []
        chunk_scores: List[List[float]] = []
        single_items: List[Tuple[int, int, int, int]] = []  # (i, j, tid, extra)

        for i, ex in enumerate(chunk):
            left = ex["before"][-380:].rstrip(" ")
            right = ex["after"][:380].lstrip(" ")
            ns = uses_space_prefix and (len(left) > 0 and not left.endswith(("\n", "(", "[", '"', "'")))
            sep_r = " " if (right and right[0] not in ".,;:!?)]}'\"") else ""
            l_ids = tok.encode(left, add_special_tokens=False)[-120:]
            r_ids = tok.encode((sep_r + right) if right else "", add_special_tokens=False)[:120]
            sp_i = len(bos_ids) + len(l_ids)
            seqs_1.append(bos_ids + l_ids + [mask_id] + r_ids + eos_ids)
            spos_1.append(sp_i)

            cands = ex["cands"]
            sc = [-14.0] * len(cands)
            chunk_scores.append(sc)
            row_for_len: Dict[int, int] = {}
            is_known = bool(ex["is_known"])

            for j, c in enumerate(cands):
                w = c[0]
                is_orig = c[5] > 0.5
                ids = get_ids(w, ns)
                if is_orig and not is_known:
                    if len(ids) == 1:
                        single_items.append((i, j, ids[0], 0))
                    else:
                        sc[j] = -14.0
                    continue
                if not ids:
                    sc[j] = -14.0
                elif len(ids) == 1:
                    single_items.append((i, j, ids[0], 0))
                elif 2 <= len(ids) <= 4:
                    tlen = len(ids)
                    r = row_for_len.get(tlen)
                    if r is None:
                        r = len(mm_seqs)
                        row_for_len[tlen] = r
                        mm_seqs.append(bos_ids + l_ids + [mask_id] * tlen + r_ids + eos_ids)
                        mm_spos.append(sp_i)
                    mm_items.append((i, j, r, tlen, ids))
                else:
                    single_items.append((i, j, ids[0], len(ids) - 1))

        # 1-mask forward pass
        max_l1 = max(len(s) for s in seqs_1)
        inp1 = torch.full((bsz, max_l1), pad_id, dtype=torch.long, device=device)
        att1 = torch.zeros((bsz, max_l1), dtype=torch.long, device=device)
        for i, seq in enumerate(seqs_1):
            inp1[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            att1[i, : len(seq)] = 1
        out1 = model(input_ids=inp1, attention_mask=att1).logits
        b_idx = torch.arange(bsz, device=device)
        pos_t = torch.tensor(spos_1, dtype=torch.long, device=device)
        lp1 = F.log_softmax(out1[b_idx, pos_t].float(), dim=-1).cpu()
        for i, j, tid, extra in single_items:
            chunk_scores[i][j] = float(lp1[i, tid].item()) - 0.6 * extra

        # Multi-mask forward pass (chunked to keep peak VRAM <= 6 GB!)
        if mm_seqs:
            mm_bs = batch_size
            mm_row_logps: Dict[int, torch.Tensor] = {}
            needed_lens_by_row: Dict[int, int] = {}
            for _, _, r, tlen, _ in mm_items:
                needed_lens_by_row[r] = tlen

            for m_start in range(0, len(mm_seqs), mm_bs):
                sub_seqs = mm_seqs[m_start : m_start + mm_bs]
                sub_spos = mm_spos[m_start : m_start + mm_bs]
                sb = len(sub_seqs)
                ml = max(len(s) for s in sub_seqs)
                minp = torch.full((sb, ml), pad_id, dtype=torch.long, device=device)
                matt = torch.zeros((sb, ml), dtype=torch.long, device=device)
                for k_i, seq in enumerate(sub_seqs):
                    minp[k_i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                    matt[k_i, : len(seq)] = 1
                mout = model(input_ids=minp, attention_mask=matt).logits
                for k_i in range(sb):
                    r_global = m_start + k_i
                    tlen = needed_lens_by_row[r_global]
                    sp_r = sub_spos[k_i]
                    mm_row_logps[r_global] = F.log_softmax(mout[k_i, sp_r : sp_r + tlen].float(), dim=-1).cpu()

            for i, j, r, tlen, ids in mm_items:
                mlp = mm_row_logps[r]
                val = sum(float(mlp[p, tid].item()) for p, tid in enumerate(ids)) / (tlen ** 0.90)
                chunk_scores[i][j] = val

        for local_i, orig_i in enumerate(batch_indices):
            all_scores[orig_i] = chunk_scores[local_i]
        done = min(start + batch_size, n_ex)
        if done % (batch_size * 40) == 0 or done == n_ex:
            elapsed = time.perf_counter() - t0
            rate = done / max(0.1, elapsed)
            print(f"  [MLM Teacher] {done}/{n_ex} ({rate:.0f} ex/s, {elapsed:.1f}s)", flush=True)

    del model
    free_gpu_memory(device)
    return all_scores


@torch.inference_mode()
def score_with_causal_teacher(
    examples: List[Dict[str, Any]],
    model_id: str,
    device: str = "cuda:0",
    seq_batch_size: int = 128,
    left_tokens: int = 36,
    right_tokens: int = 10,
    mlm_scores: Optional[List[List[float]]] = None,
    top_k: int = 5,
) -> List[List[Optional[float]]]:
    """Score top-K candidates per example with a strong Causal LM teacher: exact log P(cand + right | left).

    Always scores original (idx 0), gold (target_idx), and top MLM+channel distractors.
    Groups candidate sequences by length for minimal padding and low peak VRAM.
    """
    print(f"\n[Causal Teacher] Loading {model_id} on {device} (bf16)...", flush=True)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = tok.pad_token_id
    bos_id = tok.bos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
        trust_remote_code=True,
        use_kernels=False,
    ).to(device).eval()

    n_ex = len(examples)
    all_scores: List[List[Optional[float]]] = [[None] * len(ex["cands"]) for ex in examples]
    print(f"[Causal Teacher] Scoring {n_ex} examples (top_k={top_k}, seq_bs={seq_batch_size})...", flush=True)

    ex_chunk_size = 2000
    for c_start in range(0, n_ex, ex_chunk_size):
        c_end = min(c_start + ex_chunk_size, n_ex)
        pending: List[Tuple[int, int, List[int], int]] = []  # (ex_idx, cand_idx, seq_ids, score_start)

        for ex_i in range(c_start, c_end):
            ex = examples[ex_i]
            left = ex["before"][-220:].rstrip(" ")
            right = ex["after"][:140].lstrip(" ")
            sep_l = " " if (left and not left.endswith(("\n", "(", "[", '"', "'"))) else ""
            sep_r = " " if (right and right[0] not in ".,;:!?)]}'\"") else ""

            l_ids = tok.encode(left, add_special_tokens=False)[-left_tokens:] if left else []
            if bos_id is not None and (not l_ids or l_ids[0] != bos_id):
                l_ids = [bos_id] + l_ids
            r_ids = tok.encode((sep_r + right) if right else "", add_special_tokens=False)[:right_tokens] if right else []
            is_known = bool(ex["is_known"])
            cands = ex["cands"]

            # Pick top-K candidates to score with causal LM (always include orig=0 and gold=target_idx)
            k_tot = len(cands)
            if top_k > 0 and k_tot > top_k:
                must_keep = {0, int(ex["target_idx"])}
                m_row = mlm_scores[ex_i] if mlm_scores is not None else [0.0] * k_tot
                ranked = sorted(
                    range(k_tot),
                    key=lambda j: m_row[j] + float(cands[j][1]),
                    reverse=True,
                )
                selected = set(must_keep)
                for j in ranked:
                    if len(selected) >= top_k:
                        break
                    selected.add(j)
            else:
                selected = set(range(k_tot))

            for j in sorted(selected):
                c = cands[j]
                w = c[0]
                is_orig = c[5] > 0.5
                if is_orig and not is_known:
                    all_scores[ex_i][j] = -14.0
                    continue
                c_ids = tok.encode(f"{sep_l}{w}", add_special_tokens=False)
                if not c_ids:
                    all_scores[ex_i][j] = -14.0
                    continue
                seq = l_ids + c_ids + r_ids
                score_start = max(1, len(l_ids))
                if len(seq) <= score_start:
                    all_scores[ex_i][j] = -14.0
                    continue
                pending.append((ex_i, j, seq, score_start))

        pending.sort(key=lambda x: len(x[2]))

        for b_start in range(0, len(pending), seq_batch_size):
            batch = pending[b_start : b_start + seq_batch_size]
            bsz = len(batch)
            max_l = max(len(x[2]) for x in batch)
            inp = torch.full((bsz, max_l), pad_id, dtype=torch.long, device=device)
            att = torch.zeros((bsz, max_l), dtype=torch.long, device=device)
            for k_i, (_, _, seq, _) in enumerate(batch):
                n = len(seq)
                inp[k_i, :n] = torch.tensor(seq, dtype=torch.long, device=device)
                att[k_i, :n] = 1

            logits = model(input_ids=inp, attention_mask=att).logits  # (B, L, V) in bf16
            for k_i, (ex_i, j, seq, score_start) in enumerate(batch):
                s_idx = score_start - 1
                e_idx = len(seq) - 1
                if e_idx > s_idx:
                    sl = logits[k_i, s_idx:e_idx, :].float()
                    tg = inp[k_i, s_idx + 1 : e_idx + 1]
                    nll = F.cross_entropy(sl, tg, reduction="sum")
                    all_scores[ex_i][j] = float(-nll.item())
            del logits, inp, att

        elapsed = time.perf_counter() - t0
        rate = c_end / max(0.1, elapsed)
        print(f"  [Causal Teacher] {c_end}/{n_ex} ({rate:.0f} ex/s, {elapsed:.1f}s)", flush=True)

    del model
    free_gpu_memory(device)
    return all_scores


def combine_teacher_scores(
    examples: List[Dict[str, Any]],
    mlm_scores: Optional[List[List[float]]],
    causal_scores: Optional[List[List[Optional[float]]]],
    w_mlm: float = 0.55,
    w_causal: float = 0.45,
    w_channel: float = 1.0,
    w_freq: float = 0.08,
    known_keep_bonus: float = 1.6,
) -> List[List[float]]:
    """Combine normalized MLM + Causal teacher context scores with noisy-channel + freq + keep prior."""
    combined: List[List[float]] = []
    for i, ex in enumerate(examples):
        cands = ex["cands"]
        k = len(cands)
        c_vec = causal_scores[i] if causal_scores is not None else [None] * k
        m_vec = mlm_scores[i] if mlm_scores is not None else [0.0] * k

        # Shift causal scores so the max scored valid candidate aligns with MLM max scale
        scored_valid_j = [
            j for j in range(k)
            if c_vec[j] is not None and not (cands[j][5] > 0.5 and not ex["is_known"])
        ]
        if scored_valid_j and mlm_scores is not None:
            c_shift = max(m_vec[j] for j in scored_valid_j) - max(float(c_vec[j]) for j in scored_valid_j)
        elif scored_valid_j:
            c_shift = -max(float(c_vec[j]) for j in scored_valid_j)
        else:
            c_shift = 0.0

        row: List[float] = []
        for j, c in enumerate(cands):
            ch_lp = float(c[1])
            fr_lp = float(c[2])
            is_orig = c[5] > 0.5
            is_oov_orig = is_orig and (not ex["is_known"])
            if is_oov_orig:
                ctx_s = -14.0
            else:
                ms = m_vec[j] if mlm_scores is not None else 0.0
                cv = c_vec[j]
                if mlm_scores is not None and cv is not None:
                    ctx_s = w_mlm * ms + w_causal * (float(cv) + c_shift)
                elif mlm_scores is not None:
                    ctx_s = ms
                elif cv is not None:
                    ctx_s = float(cv) + c_shift
                else:
                    ctx_s = -14.0
            keep_b = known_keep_bonus if (is_orig and ex["is_known"]) else 0.0
            row.append(round(ctx_s + w_channel * ch_lp + w_freq * fr_lp + keep_b, 4))
        combined.append(row)
    return combined


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train-jsonl", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--mlm-teacher", default="answerdotai/ModernBERT-large")
    p.add_argument("--causal-teacher", default="LiquidAI/LFM2.5-350M")
    p.add_argument("--mlm-batch-size", type=int, default=64)
    p.add_argument("--causal-seq-batch-size", type=int, default=128)
    p.add_argument("--causal-top-k", type=int, default=5)
    p.add_argument("--w-mlm", type=float, default=0.55)
    p.add_argument("--w-causal", type=float, default=0.45)
    p.add_argument("--known-keep-bonus", type=float, default=0.0)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    t0 = time.perf_counter()
    train_path = Path(args.train_jsonl)
    examples = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Loaded {len(examples)} training examples from {train_path}.", flush=True)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    mlm_scores = None
    if args.mlm_teacher and args.mlm_teacher.lower() != "none":
        mlm_cache = out_path.with_suffix(".mlm.pt")
        if mlm_cache.exists():
            print(f"Loaded cached MLM teacher scores from {mlm_cache}.", flush=True)
            mlm_scores = torch.load(mlm_cache, map_location="cpu", weights_only=False)
        else:
            mlm_scores = score_with_mlm_teacher(
                examples, args.mlm_teacher, device=args.device, batch_size=args.mlm_batch_size
            )
            torch.save(mlm_scores, mlm_cache)

    causal_scores = None
    if args.causal_teacher and args.causal_teacher.lower() != "none":
        causal_cache = out_path.with_suffix(".causal.pt")
        if causal_cache.exists():
            print(f"Loaded cached Causal teacher scores from {causal_cache}.", flush=True)
            causal_scores = torch.load(causal_cache, map_location="cpu", weights_only=False)
        else:
            causal_scores = score_with_causal_teacher(
                examples,
                args.causal_teacher,
                device=args.device,
                seq_batch_size=args.causal_seq_batch_size,
                mlm_scores=mlm_scores,
                top_k=args.causal_top_k,
            )
            torch.save(causal_scores, causal_cache)

    combined = combine_teacher_scores(
        examples,
        mlm_scores=mlm_scores,
        causal_scores=causal_scores,
        w_mlm=args.w_mlm,
        w_causal=args.w_causal,
        known_keep_bonus=args.known_keep_bonus,
    )

    # Sanity check: teacher top-1 accuracy vs gold labels on training set!
    tot = len(examples)
    ok = sum(1 for ex, sc in zip(examples, combined) if int(max(range(len(sc)), key=lambda j: sc[j])) == ex["target_idx"])
    nw_ok = sum(1 for ex, sc in zip(examples, combined) if ex["is_changed"] and not ex["is_known"] and int(max(range(len(sc)), key=lambda j: sc[j])) == ex["target_idx"])
    nw_tot = sum(1 for ex in examples if ex["is_changed"] and not ex["is_known"])
    rw_ok = sum(1 for ex, sc in zip(examples, combined) if ex["is_changed"] and ex["is_known"] and int(max(range(len(sc)), key=lambda j: sc[j])) == ex["target_idx"])
    rw_tot = sum(1 for ex in examples if ex["is_changed"] and ex["is_known"])
    sm_ok = sum(1 for ex, sc in zip(examples, combined) if ex["is_changed"] and str(ex.get("edit_type", "")).startswith("split_merge") and int(max(range(len(sc)), key=lambda j: sc[j])) == ex["target_idx"])
    sm_tot = sum(1 for ex in examples if ex["is_changed"] and str(ex.get("edit_type", "")).startswith("split_merge"))
    print(
        f"Ensemble Teacher Top-1 Acc: overall={ok/max(1,tot)*100:.2f}% | "
        f"NW={nw_ok/max(1,nw_tot)*100:.2f}% | RW={rw_ok/max(1,rw_tot)*100:.2f}% | SM={sm_ok/max(1,sm_tot)*100:.2f}%",
        flush=True,
    )

    torch.save(
        {
            "mlm_teacher": args.mlm_teacher,
            "causal_teacher": args.causal_teacher,
            "w_mlm": args.w_mlm,
            "w_causal": args.w_causal,
            "scores": combined,
        },
        out_path,
    )
    print(f"Saved ensemble teacher scores to {out_path} in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
