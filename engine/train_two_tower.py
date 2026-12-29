"""Train the FlowFix v2 Two-Tower Context + Character Autocorrect Ranker.

Key features:
1. Exact train-vs-inference alignment:
   - Multi-subword unknown non-word originals clamped to -14.0 (single-BPE-token unknowns scored naturally)
   - Exact multi-mask scoring sum(logp)/(tok_len**0.90) for 2..4 subword candidates
   - Identical 380-char left/right context windows and 120-token side budgeting
2. Anti-forgetting KL-to-frozen-base-MLM anchor loss preserving pretrained calibration
3. Optional noisy-in-place SpellEttin backbone initialization (--init-backbone-dir)
4. Teacher-filtered multi-teacher knowledge distillation (Hard CE + ListNet KL + MarginMSE + hard-negative clean mining)
5. Compact deduplicated INT8 .safetensors export (--save-int8) with offline-ready config.json
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForMaskedLM, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.candidates import CandidateGenerator
from engine.data_corpora import build_or_load_dataset_v2
from engine.two_tower import (
    MAX_WORD_CHARS,
    TwoTowerRankerModel,
    encode_word_chars,
    save_two_tower_int8_safetensors,
)


def make_aligned_collate_fn(
    tokenizer,
    clean_weight: float = 1.35,
    rw_weight: float = 1.35,
    sm_weight: float = 1.30,
    nw_weight: float = 1.0,
):
    """Collate batch with 100% train-vs-inference alignment (single-mask + batched multi-mask)."""
    mask_token_id = tokenizer.mask_token_id
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    bos_ids = (
        [tokenizer.cls_token_id]
        if tokenizer.cls_token_id is not None
        else ([tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else [])
    )
    eos_ids = (
        [tokenizer.sep_token_id]
        if tokenizer.sep_token_id is not None
        else ([tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else [])
    )
    sample_sp = tokenizer.encode(" the", add_special_tokens=False)
    sample_ns = tokenizer.encode("the", add_special_tokens=False)
    uses_space_prefix = (sample_sp != sample_ns) and len(sample_sp) == 1
    tok_cache: Dict[str, List[int]] = {}

    def get_tok_ids(word: str, need_space: bool) -> List[int]:
        key = f"{' ' if need_space else ''}{word}"
        ids = tok_cache.get(key)
        if ids is None:
            ids = tokenizer.encode(key, add_special_tokens=False) or tokenizer.encode(word, add_special_tokens=False)
            tok_cache[key] = ids
        return ids

    def collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        bsz = len(batch)
        K = max(len(ex["cands"]) for ex in batch)

        seqs_1: List[List[int]] = []
        start_pos_1 = torch.zeros(bsz, dtype=torch.long)

        typed_chars = torch.zeros((bsz, MAX_WORD_CHARS), dtype=torch.long)
        cand_chars = torch.zeros((bsz, K, MAX_WORD_CHARS), dtype=torch.long)
        cand_tok_id = torch.zeros((bsz, K), dtype=torch.long)
        cand_extra_subwords = torch.zeros((bsz, K), dtype=torch.float32)
        cand_is_oov_orig = torch.zeros((bsz, K), dtype=torch.bool)
        cand_ch = torch.full((bsz, K), -30.0, dtype=torch.float32)
        cand_fr = torch.full((bsz, K), -15.0, dtype=torch.float32)
        cand_ed = torch.zeros((bsz, K), dtype=torch.float32)
        cand_ph = torch.zeros((bsz, K), dtype=torch.float32)
        cand_or = torch.zeros((bsz, K), dtype=torch.float32)
        cand_kn = torch.zeros((bsz, K), dtype=torch.float32)
        cand_mask = torch.zeros((bsz, K), dtype=torch.bool)
        targets = torch.zeros(bsz, dtype=torch.long)
        weights = torch.ones(bsz, dtype=torch.float32)
        is_changed = torch.zeros(bsz, dtype=torch.bool)
        is_split_merge = torch.zeros(bsz, dtype=torch.bool)

        has_teacher_any = any(ex.get("teacher_scores") is not None for ex in batch)
        teacher_scores = torch.full((bsz, K), -1e4, dtype=torch.float32) if has_teacher_any else None
        teacher_valid = torch.zeros(bsz, dtype=torch.bool) if has_teacher_any else None

        mm_seqs: List[List[int]] = []
        mm_start_pos: List[int] = []
        mm_tok_lens: List[int] = []
        mm_items: List[Tuple[int, int, int, int, List[int]]] = []

        for i, ex in enumerate(batch):
            left = ex["before"][-380:].rstrip(" ")
            right = ex["after"][:380].lstrip(" ")
            ns = uses_space_prefix and (len(left) > 0 and not left.endswith(("\n", "(", "[", '"', "'")))
            sep_r = " " if (right and right[0] not in ".,;:!?)]}'\"") else ""

            left_ids = tokenizer.encode(left, add_special_tokens=False)[-120:]
            right_ids = tokenizer.encode((sep_r + right) if right else "", add_special_tokens=False)[:120]
            s_pos = len(bos_ids) + len(left_ids)
            seqs_1.append(bos_ids + left_ids + [mask_token_id] + right_ids + eos_ids)
            start_pos_1[i] = s_pos

            typed_chars[i] = torch.tensor(encode_word_chars(ex["noisy"]), dtype=torch.long)
            targets[i] = ex["target_idx"]
            is_chg = bool(ex["is_changed"])
            is_changed[i] = is_chg
            etype = str(ex.get("edit_type", ""))
            is_sm = etype.startswith("split_merge")
            is_split_merge[i] = is_sm

            if not is_chg:
                w_val = clean_weight
                ts = ex.get("teacher_scores")
                if ts is not None and len(ts) >= 2:
                    t_orig = float(ts[0])
                    t_best_alt = max(float(x) for x in ts[1:])
                    t_gap = t_orig - t_best_alt
                    if t_gap < 0.0:
                        w_val = clean_weight * 2.5
                    elif t_gap < 3.0:
                        w_val = clean_weight * 1.5
                weights[i] = w_val
            elif is_sm:
                weights[i] = sm_weight
            elif ex["is_known"]:
                weights[i] = rw_weight
            else:
                weights[i] = nw_weight

            if has_teacher_any and ex.get("teacher_scores") is not None:
                ts = ex["teacher_scores"]
                n_ts = min(len(ts), len(ex["cands"]))
                if n_ts == len(ex["cands"]):
                    teacher_scores[i, :n_ts] = torch.tensor(ts[:n_ts], dtype=torch.float32)
                    teacher_valid[i] = True

            kn_val = 1.0 if ex["is_known"] else 0.0
            row_for_len: Dict[int, int] = {}
            for j, (w, ch_lp, f_lp, ed, ph, is_orig) in enumerate(ex["cands"]):
                cand_chars[i, j] = torch.tensor(encode_word_chars(w), dtype=torch.long)
                cand_ch[i, j] = ch_lp
                cand_fr[i, j] = f_lp
                cand_ed[i, j] = ed
                cand_ph[i, j] = ph
                cand_or[i, j] = is_orig
                cand_kn[i, j] = kn_val
                cand_mask[i, j] = True

                tids = get_tok_ids(w, ns)
                if is_orig > 0.5 and not ex["is_known"]:
                    if len(tids) == 1:
                        cand_tok_id[i, j] = tids[0]
                        cand_extra_subwords[i, j] = 0.0
                    else:
                        cand_is_oov_orig[i, j] = True
                    continue

                if not tids:
                    cand_is_oov_orig[i, j] = True
                elif len(tids) == 1:
                    cand_tok_id[i, j] = tids[0]
                    cand_extra_subwords[i, j] = 0.0
                elif 2 <= len(tids) <= 4:
                    tlen = len(tids)
                    mm_row = row_for_len.get(tlen)
                    if mm_row is None:
                        mm_row = len(mm_seqs)
                        row_for_len[tlen] = mm_row
                        mm_seqs.append(bos_ids + left_ids + [mask_token_id] * tlen + right_ids + eos_ids)
                        mm_start_pos.append(s_pos)
                        mm_tok_lens.append(tlen)
                    mm_items.append((i, j, mm_row, tlen, tids))
                else:
                    cand_tok_id[i, j] = tids[0]
                    cand_extra_subwords[i, j] = float(len(tids) - 1)

        max_len_1 = max(len(s) for s in seqs_1)
        input_ids = torch.full((bsz, max_len_1), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len_1), dtype=torch.long)
        for i, seq in enumerate(seqs_1):
            n = len(seq)
            input_ids[i, :n] = torch.tensor(seq, dtype=torch.long)
            attention_mask[i, :n] = 1

        if mm_seqs:
            m_bsz = len(mm_seqs)
            max_len_mm = max(len(s) for s in mm_seqs)
            mm_input_ids = torch.full((m_bsz, max_len_mm), pad_token_id, dtype=torch.long)
            mm_attention_mask = torch.zeros((m_bsz, max_len_mm), dtype=torch.long)
            for r, seq in enumerate(mm_seqs):
                n = len(seq)
                mm_input_ids[r, :n] = torch.tensor(seq, dtype=torch.long)
                mm_attention_mask[r, :n] = 1

            n_items = len(mm_items)
            mm_item_b = torch.tensor([x[0] for x in mm_items], dtype=torch.long)
            mm_item_c = torch.tensor([x[1] for x in mm_items], dtype=torch.long)
            mm_item_r = torch.tensor([x[2] for x in mm_items], dtype=torch.long)
            mm_item_len = torch.tensor([x[3] for x in mm_items], dtype=torch.long)
            mm_item_start = torch.tensor([mm_start_pos[x[2]] for x in mm_items], dtype=torch.long)
            mm_item_tids = torch.zeros((n_items, 4), dtype=torch.long)
            for idx_it, (_, _, _, tlen, tids) in enumerate(mm_items):
                mm_item_tids[idx_it, :tlen] = torch.tensor(tids, dtype=torch.long)
        else:
            mm_input_ids = None
            mm_attention_mask = None
            mm_item_b = mm_item_c = mm_item_r = mm_item_len = mm_item_start = mm_item_tids = None

        out: Dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "mask_positions": start_pos_1,
            "typed_chars": typed_chars,
            "cand_chars": cand_chars,
            "cand_tok_id": cand_tok_id,
            "cand_extra_subwords": cand_extra_subwords,
            "cand_is_oov_orig": cand_is_oov_orig,
            "cand_ch": cand_ch,
            "cand_fr": cand_fr,
            "cand_ed": cand_ed,
            "cand_ph": cand_ph,
            "cand_or": cand_or,
            "cand_kn": cand_kn,
            "cand_mask": cand_mask,
            "targets": targets,
            "weights": weights,
            "is_changed": is_changed,
            "is_split_merge": is_split_merge,
            "mm_input_ids": mm_input_ids,
            "mm_attention_mask": mm_attention_mask,
            "mm_item_b": mm_item_b,
            "mm_item_c": mm_item_c,
            "mm_item_r": mm_item_r,
            "mm_item_len": mm_item_len,
            "mm_item_start": mm_item_start,
            "mm_item_tids": mm_item_tids,
        }
        if teacher_scores is not None:
            out["teacher_scores"] = teacher_scores
            out["teacher_valid"] = teacher_valid
        return out

    return collate


def compute_aligned_logits(
    model: TwoTowerRankerModel,
    batch: Dict[str, Any],
    device: str,
    use_bf16: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run exact inference-aligned forward pass, returning (ranking_logits [B, K], mask_lp [B, V])."""
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        ctx_vec, mask_lp = model.encode_context(
            batch["input_ids"], batch["attention_mask"], batch["mask_positions"], slice_lm_head=True
        )
        # 1. Single-token & >4-token candidates
        cand_mlm_lp = mask_lp.gather(1, batch["cand_tok_id"]) - 0.6 * batch["cand_extra_subwords"]

        # 2. Exact 2..4 subword multi-mask candidates (sliced BEFORE lm_head for speed & VRAM!)
        mm_input_ids = batch["mm_input_ids"]
        if mm_input_ids is not None and mm_input_ids.size(0) > 0:
            r_idx = batch["mm_item_r"]
            s_pos = batch["mm_item_start"]
            t_len = batch["mm_item_len"]
            tids = batch["mm_item_tids"]

            max_pos = mm_input_ids.size(1) - 1
            offsets = torch.arange(4, device=device).unsqueeze(0)
            pos_mat = (s_pos.unsqueeze(1) + offsets).clamp(max=max_pos)
            valid_pos = offsets < t_len.unsqueeze(1)

            if model._head_kind != "generic":
                mm_hidden = model._encode_hidden(mm_input_ids, batch["mm_attention_mask"])
                mh = mm_hidden[r_idx.unsqueeze(1), pos_mat]  # (N, 4, H)
                gathered_logits = model._apply_lm_head(mh).float()  # (N, 4, V)
            else:
                mm_out = model.backbone(input_ids=mm_input_ids, attention_mask=batch["mm_attention_mask"])
                gathered_logits = mm_out.logits[r_idx.unsqueeze(1), pos_mat].float()

            gathered_lp = F.log_softmax(gathered_logits, dim=-1)
            tok_lp = gathered_lp.gather(2, tids.unsqueeze(-1)).squeeze(-1) * valid_pos.float()
            mm_scores = tok_lp.sum(dim=-1) / (t_len.float() ** 0.90)

            cand_mlm_lp = cand_mlm_lp.clone()
            cand_mlm_lp[batch["mm_item_b"], batch["mm_item_c"]] = mm_scores

        # 3. Exact OOV multi-subword unknown non-word original clamping (-14.0)
        cand_mlm_lp = torch.where(
            batch["cand_is_oov_orig"],
            torch.full_like(cand_mlm_lp, -14.0),
            cand_mlm_lp,
        )

        # 4. Exact delta vs original (index 0 is always original)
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
    return logits, mask_lp


def compute_distill_losses(
    logits: torch.Tensor,
    teacher_scores: torch.Tensor,
    cand_mask: torch.Tensor,
    targets: torch.Tensor,
    tau: float = 2.0,
    filter_teacher_agree: bool = True,
    teacher_valid: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute teacher-filtered ListNet KL (at temperature tau) + MarginMSE."""
    t_masked = teacher_scores.masked_fill(~cand_mask, -1e4)
    s_masked = logits.masked_fill(~cand_mask, -1e4)

    agree_mask = (
        (t_masked.argmax(dim=-1) == targets).float()
        if filter_teacher_agree
        else torch.ones_like(targets, dtype=torch.float32)
    )
    if teacher_valid is not None:
        agree_mask = agree_mask * teacher_valid.float()

    t_probs = F.softmax(t_masked / tau, dim=-1)
    s_log_probs = F.log_softmax(s_masked / tau, dim=-1)
    kl_elem = t_probs * (torch.log(t_probs.clamp(min=1e-8)) - s_log_probs)
    kl_elem = kl_elem.masked_fill(~cand_mask, 0.0)
    listnet_kl = kl_elem.sum(dim=-1) * (tau * tau) * agree_mask

    bsz = logits.size(0)
    b_idx = torch.arange(bsz, device=logits.device)
    s_gold = s_masked[b_idx, targets]
    t_gold = t_masked[b_idx, targets]

    neg_mask = cand_mask.clone()
    neg_mask[b_idx, targets] = False
    t_negs = t_masked.masked_fill(~neg_mask, -1e4)
    hard_neg_idx = t_negs.argmax(dim=-1)
    s_hard_neg = s_masked[b_idx, hard_neg_idx]
    t_hard_neg = t_masked[b_idx, hard_neg_idx]

    t_margin_hard = (t_gold - t_hard_neg).clamp(-12.0, 12.0)
    s_margin_hard = s_gold - s_hard_neg
    margin_mse = F.smooth_l1_loss(s_margin_hard, t_margin_hard, reduction="none", beta=2.0) * agree_mask

    s_margin_orig = s_gold - s_masked[:, 0]
    t_margin_orig = (t_gold - t_masked[:, 0]).clamp(-12.0, 12.0)
    is_changed = (targets != 0).float()
    margin_orig_mse = F.smooth_l1_loss(s_margin_orig, t_margin_orig, reduction="none", beta=2.0) * is_changed * agree_mask

    return listnet_kl, margin_mse + 0.5 * margin_orig_mse


def freeze_bottom_encoder_layers(backbone: torch.nn.Module, num_layers: int) -> int:
    """Optionally freeze embedding + bottom N transformer layers to protect pretrained features."""
    if num_layers <= 0:
        return 0
    frozen = 0
    inner = getattr(backbone, "model", None) or getattr(backbone, "roberta", None)
    if inner is None:
        return 0
    emb = getattr(inner, "embeddings", None)
    if emb is not None:
        for p in emb.parameters():
            p.requires_grad = False
            frozen += p.numel()
    layers = getattr(inner, "layers", None)
    if layers is None and hasattr(inner, "encoder"):
        layers = getattr(inner.encoder, "layer", None)
    if layers is not None:
        for layer in list(layers)[:num_layers]:
            for p in layer.parameters():
                p.requires_grad = False
                frozen += p.numel()
    return frozen


def attach_teacher_scores(
    examples: List[Dict[str, Any]],
    scores_path: Path,
) -> int:
    """Attach precomputed offline teacher scores (aligned by index) to examples."""
    data = torch.load(scores_path, map_location="cpu", weights_only=False)
    scores_list = data["scores"] if isinstance(data, dict) else data
    if len(scores_list) != len(examples):
        raise ValueError(f"Teacher scores length {len(scores_list)} != examples length {len(examples)}")
    attached = 0
    for ex, sc in zip(examples, scores_list):
        if sc is not None and len(sc) == len(ex["cands"]):
            ex["teacher_scores"] = sc
            attached += 1
        else:
            ex["teacher_scores"] = None
    return attached


def train(args: argparse.Namespace) -> None:
    device = args.device
    use_bf16 = device.startswith("cuda")
    torch.manual_seed(args.seed)
    t_start = time.perf_counter()

    cand_gen = CandidateGenerator(max_symspell_dist=2)
    cache_dir = Path(args.data_cache_dir)
    train_ex, val_ex = build_or_load_dataset_v2(
        cand_gen=cand_gen,
        num_sentences=args.num_sentences,
        max_examples=args.max_examples,
        max_candidates=args.max_candidates,
        include_real_corpora=not args.no_real_corpora,
        seed=args.seed,
        cache_dir=cache_dir,
    )

    use_distill = False
    if args.teacher_scores:
        tp = Path(args.teacher_scores)
        n_att = attach_teacher_scores(train_ex, tp)
        print(f"Attached offline teacher scores to {n_att}/{len(train_ex)} training examples from {tp}.", flush=True)
        use_distill = True

    load_src = args.init_backbone_dir or args.backbone
    tokenizer = AutoTokenizer.from_pretrained(load_src, trust_remote_code=True)
    model = TwoTowerRankerModel(
        backbone_id=load_src,
        proj_dim=args.proj_dim,
        trust_remote_code=True,
        dtype=torch.float32,
    ).to(device)
    model.backbone_id = args.backbone
    if args.init_backbone_dir:
        print(f"Initialized backbone from pretrained local dir: {args.init_backbone_dir}", flush=True)

    # Frozen bf16 reference copy of the initial MLM backbone for KL anti-forgetting anchor
    frozen_backbone = None
    if args.kl_anchor_weight > 0.0:
        frozen_backbone = copy.deepcopy(model.backbone).to(
            device=device, dtype=torch.bfloat16 if use_bf16 else torch.float32
        ).eval()
        for p in frozen_backbone.parameters():
            p.requires_grad = False
        print(f"Initialized frozen base MLM anchor (kl_anchor_weight={args.kl_anchor_weight}).", flush=True)

    if args.freeze_bottom_layers > 0:
        n_frz = freeze_bottom_encoder_layers(model.backbone, args.freeze_bottom_layers)
        print(f"Froze bottom {args.freeze_bottom_layers} encoder layers ({n_frz/1e6:.2f}M params).", flush=True)

    collate = make_aligned_collate_fn(
        tokenizer,
        clean_weight=args.clean_weight,
        rw_weight=args.rw_weight,
        sm_weight=args.sm_weight,
        nw_weight=args.nw_weight,
    )
    train_loader = DataLoader(train_ex, batch_size=args.batch_size, shuffle=True, collate_fn=collate, num_workers=0)
    val_loader = DataLoader(val_ex, batch_size=args.batch_size, shuffle=False, collate_fn=collate, num_workers=0)

    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.backbone_lr, "weight_decay": 0.01},
            {"params": head_params, "lr": args.head_lr, "weight_decay": 0.01},
        ]
    )
    total_steps = len(train_loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(80, int(total_steps * 0.06)),
        num_training_steps=total_steps,
    )

    best_val_score = -1e9
    best_val_loss = float("inf")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Training TwoTowerRanker ({args.backbone}) on {device}: "
        f"{len(train_ex)} train, {len(val_ex)} val, {args.epochs} epochs, {total_steps} steps, "
        f"distill={use_distill}, kl_anchor={args.kl_anchor_weight}, b_lr={args.backbone_lr}, h_lr={args.head_lr}.",
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_ce = 0.0
        running_anc = 0.0
        running_kd = 0.0
        n_batches = 0
        e_t0 = time.perf_counter()

        for step, batch in enumerate(train_loader, 1):
            batch = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                for k, v in batch.items()
            }
            optimizer.zero_grad(set_to_none=True)

            logits, mask_lp = compute_aligned_logits(model, batch, device, use_bf16=use_bf16)

            per_ex_ce = F.cross_entropy(logits, batch["targets"], reduction="none")
            ce_loss = (per_ex_ce * batch["weights"]).mean()
            loss = args.ce_weight * ce_loss

            anc_val = 0.0
            if frozen_backbone is not None and args.kl_anchor_weight > 0.0:
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        if model._head_kind == "modernbert":
                            bh = frozen_backbone.model(
                                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
                            )[0]
                            b_idx = torch.arange(batch["input_ids"].size(0), device=device)
                            base_logits = frozen_backbone.decoder(
                                frozen_backbone.head(bh[b_idx, batch["mask_positions"]])
                            ).float()
                        else:
                            base_out = frozen_backbone(
                                input_ids=batch["input_ids"],
                                attention_mask=batch["attention_mask"],
                            )
                            b_idx = torch.arange(batch["input_ids"].size(0), device=device)
                            base_logits = base_out.logits[b_idx, batch["mask_positions"]].float()
                    base_lp = F.log_softmax(base_logits, dim=-1)
                kl_anc = F.kl_div(mask_lp, base_lp, log_target=True, reduction="batchmean")
                loss = loss + args.kl_anchor_weight * kl_anc
                anc_val = float(kl_anc.item())

            kd_val = 0.0
            if use_distill and "teacher_scores" in batch:
                listnet_kl, margin_mse = compute_distill_losses(
                    logits,
                    batch["teacher_scores"],
                    batch["cand_mask"],
                    batch["targets"],
                    tau=args.kd_temp,
                    teacher_valid=batch.get("teacher_valid"),
                )
                kd_loss = (
                    args.kd_kl_weight * (listnet_kl * batch["weights"]).mean()
                    + args.kd_margin_weight * margin_mse.mean()
                )
                loss = loss + kd_loss
                kd_val = float(kd_loss.item())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.item())
            running_ce += float(ce_loss.item())
            running_anc += anc_val
            running_kd += kd_val
            n_batches += 1
            if step % 250 == 0 or step == len(train_loader):
                vram_gb = (
                    torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
                    if device.startswith("cuda")
                    else 0.0
                )
                print(
                    f"  Epoch {epoch}/{args.epochs} step {step}/{len(train_loader)} "
                    f"loss={running_loss / n_batches:.4f} ce={running_ce / n_batches:.4f} "
                    f"anc={running_anc / n_batches:.4f} kd={running_kd / n_batches:.4f} "
                    f"peak_vram={vram_gb:.2f}GB ({time.perf_counter() - e_t0:.1f}s)",
                    flush=True,
                )

        # Validation
        model.eval()
        val_loss = 0.0
        val_total = 0
        val_correct = 0
        val_clean_tot = 0
        val_clean_fp = 0
        val_nw_tot = 0
        val_nw_ok = 0
        val_rw_tot = 0
        val_rw_ok = 0
        val_sm_tot = 0
        val_sm_ok = 0

        with torch.inference_mode():
            for batch in val_loader:
                batch = {
                    k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                    for k, v in batch.items()
                }
                logits, _ = compute_aligned_logits(model, batch, device, use_bf16=use_bf16)
                vloss = F.cross_entropy(logits, batch["targets"]).item()
                bsz_v = batch["targets"].size(0)
                val_loss += vloss * bsz_v
                preds = logits.argmax(dim=-1)
                correct = preds == batch["targets"]
                val_correct += int(correct.sum().item())
                val_total += bsz_v

                is_clean = ~batch["is_changed"]
                is_sm = batch["is_split_merge"] & batch["is_changed"]
                is_rw = batch["is_changed"] & (~is_sm) & (batch["cand_kn"][:, 0] > 0.5)
                is_nw = batch["is_changed"] & (~is_sm) & (batch["cand_kn"][:, 0] <= 0.5)

                val_clean_tot += int(is_clean.sum().item())
                val_clean_fp += int(((preds != 0) & is_clean).sum().item())
                val_nw_tot += int(is_nw.sum().item())
                val_nw_ok += int((correct & is_nw).sum().item())
                val_rw_tot += int(is_rw.sum().item())
                val_rw_ok += int((correct & is_rw).sum().item())
                val_sm_tot += int(is_sm.sum().item())
                val_sm_ok += int((correct & is_sm).sum().item())

        avg_vloss = val_loss / max(1, val_total)
        val_acc = val_correct / max(1, val_total) * 100.0
        val_fpr = val_clean_fp / max(1, val_clean_tot) * 100.0
        nw_acc = val_nw_ok / max(1, val_nw_tot) * 100.0
        rw_acc = val_rw_ok / max(1, val_rw_tot) * 100.0
        sm_acc = val_sm_ok / max(1, val_sm_tot) * 100.0
        val_score = val_acc - 2.0 * val_fpr - 5.0 * avg_vloss

        print(
            f"==> Epoch {epoch} VAL: loss={avg_vloss:.4f} | acc={val_acc:.2f}% | "
            f"NW={nw_acc:.1f}% RW={rw_acc:.1f}% SM={sm_acc:.1f}% | clean_FPR={val_fpr:.2f}%",
            flush=True,
        )

        if val_score > best_val_score or (epoch == 1 and best_val_score == -1e9):
            best_val_score = val_score
            best_val_loss = min(best_val_loss, avg_vloss)
            if args.save_int8:
                mb = save_two_tower_int8_safetensors(model, out_dir / "two_tower_weights.safetensors")
                pt_old = out_dir / "two_tower_weights.pt"
                if pt_old.exists():
                    pt_old.unlink()
                weight_fmt = f"int8_safetensors ({mb:.1f} MB)"
            else:
                state_to_save = model.state_dict()
                if args.save_bf16:
                    state_to_save = {
                        k: (v.to(torch.bfloat16) if v.is_floating_point() else v)
                        for k, v in state_to_save.items()
                    }
                torch.save(state_to_save, out_dir / "two_tower_weights.pt")
                sf_old = out_dir / "two_tower_weights.safetensors"
                if sf_old.exists():
                    sf_old.unlink()
                weight_fmt = "bf16_pt" if args.save_bf16 else "fp32_pt"

            cfg = copy.deepcopy(model.backbone.config)
            if hasattr(cfg, "auto_map"):
                cfg.auto_map = None
            cfg.save_pretrained(str(out_dir))
            tokenizer.save_pretrained(str(out_dir))
            (out_dir / "ranker_config.json").write_text(
                json.dumps(
                    {
                        "backbone_id": args.backbone,
                        "init_backbone_dir": str(args.init_backbone_dir) if args.init_backbone_dir else None,
                        "proj_dim": args.proj_dim,
                        "best_val_loss": round(avg_vloss, 4),
                        "val_acc": round(val_acc, 2),
                        "val_nw_acc": round(nw_acc, 2),
                        "val_rw_acc": round(rw_acc, 2),
                        "val_sm_acc": round(sm_acc, 2),
                        "val_clean_fpr": round(val_fpr, 2),
                        "train_examples": len(train_ex),
                        "epochs": args.epochs,
                        "kl_anchor_weight": args.kl_anchor_weight,
                        "distilled": use_distill,
                        "multi_mask_exp": 0.90,
                        "oov_clamp_multi_only": True,
                        "weight_format": weight_fmt,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"    Saved best checkpoint ({weight_fmt}) to {out_dir}", flush=True)

    print(f"Finished training in {time.perf_counter() - t_start:.1f}s.", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", default="jhu-clsp/ettin-encoder-32m")
    p.add_argument("--init-backbone-dir", default=None, help="Optional pretrained local backbone dir (e.g. SpellEttin)")
    p.add_argument("--output-dir", default=str(ROOT / "checkpoints" / "flowfix-two-tower-ettin32m"))
    p.add_argument("--data-cache-dir", default=str(ROOT / "checkpoints" / "data_h1"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num-sentences", type=int, default=36000)
    p.add_argument("--max-examples", type=int, default=100000)
    p.add_argument("--max-candidates", type=int, default=12)
    p.add_argument("--no-real-corpora", action="store_true")
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--backbone-lr", type=float, default=1.5e-5)
    p.add_argument("--head-lr", type=float, default=3e-4)
    p.add_argument("--proj-dim", type=int, default=256)
    p.add_argument("--kl-anchor-weight", type=float, default=0.35)
    p.add_argument("--freeze-bottom-layers", type=int, default=0)
    p.add_argument("--clean-weight", type=float, default=1.35)
    p.add_argument("--rw-weight", type=float, default=1.35)
    p.add_argument("--sm-weight", type=float, default=1.30)
    p.add_argument("--nw-weight", type=float, default=1.0)
    p.add_argument("--ce-weight", type=float, default=1.0)
    p.add_argument("--teacher-scores", default=None)
    p.add_argument("--kd-temp", type=float, default=2.0)
    p.add_argument("--kd-kl-weight", type=float, default=0.65)
    p.add_argument("--kd-margin-weight", type=float, default=0.25)
    p.add_argument("--save-bf16", action="store_true")
    p.add_argument("--save-int8", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    train(p.parse_args())


if __name__ == "__main__":
    main()
