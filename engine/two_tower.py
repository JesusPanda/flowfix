"""Two-Tower Context + Character Autocorrect Ranker (built on Ettin / ModernBERT / RoBERTa encoders).

FlowFix v2 inference stack:
- Sliced-before-lm_head encoder execution (50k-vocab projection runs ONLY on masked positions)
- Unified single-pass forward combining 1-mask + 2..4-mask rows, CharCNN, and fusion head
- Windows-native static-bucket torch.cuda.CUDAGraph capture (sub-2ms p50 on GPU, zero Triton dep)
- Rust backend_tokenizer fast path + deduplicated per-channel INT8 weight-only .safetensors loader
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file as safetensors_save_file
from transformers import AutoConfig, AutoModelForMaskedLM, AutoTokenizer

try:
    from transformers.initialization import no_init_weights
except ImportError:  # Other transformers versions: load the same weights, only slower
    from contextlib import nullcontext as no_init_weights

from engine.candidates import Candidate
from engine.scorers import (
    SEQ_BUCKETS,
    BaseContextScorer,
    ScoreRequest,
    get_vram_mb,
    needs_fixed_shapes,
    round_up_candidates,
    round_up_count,
    round_up_length,
)

# Printable ASCII character vocabulary (0=PAD, 1=UNK, 2..97=ASCII 32..127)
CHAR_VOCAB_SIZE = 98
MAX_WORD_CHARS = 24

# Static CUDA Graph bucket configurations (Windows-native, zero Triton dependency)
GRAPH_SEQ_BUCKETS: Tuple[int, ...] = SEQ_BUCKETS
GRAPH_MAX_CANDS: int = 16
# (B_items, B_rows, seq_buckets) covering single-word (with 0..3 multi-token groups) & 1..8 word batches
GRAPH_BUCKET_SPECS: Tuple[Tuple[int, int, Tuple[int, ...]], ...] = (
    (1, 1, (32, 64, 128, 256)),
    (1, 2, (32, 64, 128, 256)),
    (1, 4, (32, 64, 128, 256)),
    (4, 4, (32, 64, 128)),
    (4, 12, (32, 64, 128)),
    (8, 8, (32, 64, 128)),
    (8, 20, (32, 64, 128)),
)


# Reuse per-device CUDA warmup/capture streams across scorer instances so cuBLAS workspaces
# are not reallocated on repeated model switches (~18 MB/switch leak on Ampere/Blackwell otherwise).
_CUDA_GRAPH_STREAMS: Dict[int, Tuple[torch.cuda.Stream, torch.cuda.Stream]] = {}


def _get_cuda_graph_streams(device_idx: int) -> Tuple[torch.cuda.Stream, torch.cuda.Stream]:
    pair = _CUDA_GRAPH_STREAMS.get(device_idx)
    if pair is None:
        dev = torch.device(f"cuda:{device_idx}")
        pair = (torch.cuda.Stream(device=dev), torch.cuda.Stream(device=dev))
        _CUDA_GRAPH_STREAMS[device_idx] = pair
    return pair


def save_two_tower_int8_safetensors(
    model_or_state: Union[nn.Module, Dict[str, torch.Tensor]],
    out_path: Union[str, Path],
) -> float:
    """Save deduplicated per-channel INT8 weight-only .safetensors (3x smaller on disk, lossless).

    - Deduplicates tied weights (e.g. backbone token embeddings & LM decoder weight) via storage
      pointer + shape + stride + dtype + device and stores the tie map in safetensors metadata.
    - Quantizes 2D floating-point weight matrices (>= 4096 elements) to symmetric per-row INT8 + FP32 scale.
    - Keeps small tensors (< 4096 elements: fusion head, LayerNorms, biases, scales) in FP32 and larger
      non-2D tensors (e.g. Conv1d) in BF16.
    Returns file size in MB.
    """
    state = model_or_state.state_dict() if isinstance(model_or_state, nn.Module) else dict(model_or_state)
    # Also detect known tied embedding/LM-head pairs when given a detached state_dict loaded from .pt
    for emb_k, dec_k in (
        ("backbone.model.embeddings.tok_embeddings.weight", "backbone.decoder.weight"),
        ("backbone.roberta.embeddings.word_embeddings.weight", "backbone.lm_head.decoder.weight"),
        ("backbone.bert.embeddings.word_embeddings.weight", "backbone.cls.predictions.decoder.weight"),
    ):
        if emb_k in state and dec_k in state and state[emb_k].data_ptr() != state[dec_k].data_ptr():
            if state[emb_k].shape == state[dec_k].shape and torch.equal(state[emb_k], state[dec_k]):
                state[dec_k] = state[emb_k]

    seen_ptrs: Dict[Tuple[int, Tuple[int, ...], Tuple[int, ...], str, str], str] = {}
    tied: Dict[str, str] = {}
    tensors: Dict[str, torch.Tensor] = {}

    for key, raw in state.items():
        ptr_key = (raw.data_ptr(), tuple(raw.shape), tuple(raw.stride()), str(raw.dtype), str(raw.device))
        if raw.numel() > 0 and ptr_key in seen_ptrs:
            tied[key] = seen_ptrs[ptr_key]
            continue
        if raw.numel() > 0:
            seen_ptrs[ptr_key] = key

        t = raw.detach().cpu().contiguous()
        if t.ndim == 2 and t.numel() >= 4096 and t.is_floating_point():
            t_f = t.float()
            scale = t_f.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
            q = torch.round(t_f / scale).clamp(-127, 127).to(torch.int8)
            tensors[key] = q
            tensors[f"{key}.__scale__"] = scale.to(torch.float32)
        elif t.is_floating_point():
            tensors[key] = t.to(torch.float32 if t.numel() < 4096 else torch.bfloat16)
        else:
            tensors[key] = t

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(out.parent), prefix=f".{out.stem}.", suffix=".tmp")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        safetensors_save_file(
            tensors,
            str(tmp),
            metadata={"format": "flowfix_int8_v1", "tied": json.dumps(tied)},
        )
        tmp.replace(out)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return out.stat().st_size / (1024.0 * 1024.0)


def load_two_tower_weights(ckpt_dir: Path, load_dtype: torch.dtype) -> Dict[str, torch.Tensor]:
    """Load TwoTower weights from deduplicated INT8 .safetensors (preferred) or legacy .pt."""
    sf_path = ckpt_dir / "two_tower_weights.safetensors"
    if sf_path.exists():
        state: Dict[str, torch.Tensor] = {}
        used_scales: set[str] = set()
        # One tensor at a time, so the packed and unpacked weights are never all in memory together
        with safe_open(str(sf_path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            if meta.get("format") != "flowfix_int8_v1":
                raise ValueError(f"Unsupported safetensors format in {sf_path}: {meta.get('format')!r}")
            names = set(f.keys())
            for k in f.keys():
                if k.endswith(".__scale__"):
                    continue
                t = f.get_tensor(k)
                scale_key = f"{k}.__scale__"
                if t.dtype == torch.int8:
                    if scale_key not in names:
                        raise ValueError(f"Malformed INT8 checkpoint {sf_path}: missing scale tensor {scale_key!r}")
                    scale = f.get_tensor(scale_key).float()
                    if t.ndim != 2 or tuple(scale.shape) != (t.shape[0], 1):
                        raise ValueError(
                            f"Malformed INT8 scale shape for {k!r}: weight={tuple(t.shape)}, scale={tuple(scale.shape)}"
                        )
                    if not torch.isfinite(scale).all() or (scale <= 0).any():
                        raise ValueError(f"Malformed INT8 scale values (non-finite or <=0) for {k!r}")
                    used_scales.add(scale_key)
                    state[k] = t.float().mul_(scale).to(load_dtype)
                elif scale_key in names:
                    raise ValueError(f"Unexpected scale tensor {scale_key!r} for non-int8 weight {k!r} ({t.dtype})")
                elif t.is_floating_point():
                    # A copy, because the original keeps the whole file mapped
                    state[k] = t.to(load_dtype, copy=True)
                else:
                    state[k] = t.clone()

        orphan_scales = [k for k in names if k.endswith(".__scale__") and k not in used_scales]
        if orphan_scales:
            raise ValueError(f"Orphan scale tensors in {sf_path}: {orphan_scales[:5]}")

        tied_map = json.loads(meta.get("tied", "{}"))
        for dst_k, src_k in tied_map.items():
            if src_k not in state:
                raise ValueError(f"Malformed tied weight map in {sf_path}: {dst_k!r} -> missing {src_k!r}")
            state[dst_k] = state[src_k]
        return state

    pt_path = ckpt_dir / "two_tower_weights.pt"
    return torch.load(pt_path, map_location="cpu", weights_only=True)


def encode_word_chars(word: str, max_len: int = MAX_WORD_CHARS) -> List[int]:
    ids = []
    for ch in word.lower()[:max_len]:
        code = ord(ch)
        if 32 <= code <= 127:
            ids.append(code - 30)
        else:
            ids.append(1)
    if len(ids) < max_len:
        ids.extend([0] * (max_len - len(ids)))
    return ids


class CharEncoder(nn.Module):
    """Tiny multi-scale Character CNN embedding any word (or mangled typo) into R^proj_dim."""

    def __init__(self, embed_dim: int = 64, proj_dim: int = 256) -> None:
        super().__init__()
        self.emb = nn.Embedding(CHAR_VOCAB_SIZE, embed_dim, padding_idx=0)
        self.conv2 = nn.Conv1d(embed_dim, 96, kernel_size=2, padding=1)
        self.conv3 = nn.Conv1d(embed_dim, 96, kernel_size=3, padding=1)
        self.conv4 = nn.Conv1d(embed_dim, 96, kernel_size=4, padding=2)
        self.proj = nn.Sequential(
            nn.Linear(96 * 3 * 2, proj_dim),
            nn.GELU(),
            nn.LayerNorm(proj_dim),
            nn.Linear(proj_dim, proj_dim),
        )

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        # char_ids: (B, L)
        x = self.emb(char_ids).transpose(1, 2)  # (B, E, L)
        c2 = F.gelu(self.conv2(x))
        c3 = F.gelu(self.conv3(x))
        c4 = F.gelu(self.conv4(x))
        pooled = torch.cat(
            [
                c2.max(dim=-1).values, c2.mean(dim=-1),
                c3.max(dim=-1).values, c3.mean(dim=-1),
                c4.max(dim=-1).values, c4.mean(dim=-1),
            ],
            dim=-1,
        )
        return F.normalize(self.proj(pooled), p=2, dim=-1)


class TwoTowerRankerModel(nn.Module):
    """Hybrid Two-Tower Ranker:
    - Backbone bidirectional MLM encoder (e.g. Ettin-17M / 32M / 68M / RoBERTa)
    - Character CNN tower embedding typed word + candidate words
    - Calibrated fusion head combining MLM log-prob, context-char dot product, typed-char dot product,
      and noisy-channel features into a crisp per-candidate ranking logit.
    """

    NUM_EXTRA_FEATS = 8  # [mlm_lp, ctx_char_sim, typed_char_sim, ch_lp, freq_lp, edit_dist, phon, is_orig]

    def __init__(
        self,
        backbone_id: str = "jhu-clsp/ettin-encoder-32m",
        proj_dim: int = 256,
        trust_remote_code: bool = True,
        dtype: torch.dtype = torch.float32,
        backbone_config=None,
    ) -> None:
        super().__init__()
        self.backbone_id = backbone_id
        self.proj_dim = proj_dim
        if backbone_config is not None:
            # Self-contained offline instantiation: zero HuggingFace Hub access needed
            # because 100% of weights are loaded from local checkpoint immediately after.
            with no_init_weights():
                self.backbone = AutoModelForMaskedLM.from_config(backbone_config)
            self.backbone.tie_weights()
            if dtype != torch.float32:
                self.backbone = self.backbone.to(dtype=dtype)
        else:
            self.backbone = AutoModelForMaskedLM.from_pretrained(
                backbone_id,
                dtype=dtype,
                trust_remote_code=trust_remote_code,
                use_kernels=False,
            )
        hidden_size = self.backbone.config.hidden_size
        self.ctx_proj = nn.Sequential(
            nn.Linear(hidden_size, proj_dim),
            nn.GELU(),
            nn.LayerNorm(proj_dim),
            nn.Linear(proj_dim, proj_dim),
        )
        self.char_encoder = CharEncoder(embed_dim=64, proj_dim=proj_dim)
        self.fusion_head = nn.Sequential(
            nn.Linear(self.NUM_EXTRA_FEATS + 2, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        # Learnable temperature / scaling
        self.ctx_scale = nn.Parameter(torch.tensor(6.0))
        self.char_scale = nn.Parameter(torch.tensor(4.0))
        self._head_kind = self._detect_backbone_head_kind()

    def _detect_backbone_head_kind(self) -> str:
        """Detect encoder body + LM head split so lm_head runs ONLY on masked positions."""
        bb = self.backbone
        if hasattr(bb, "model") and hasattr(bb, "head") and hasattr(bb, "decoder"):
            return "modernbert"
        if hasattr(bb, "roberta") and hasattr(bb, "lm_head"):
            return "roberta"
        if hasattr(bb, "bert") and hasattr(bb, "cls"):
            return "bert"
        if hasattr(bb, "deberta") and hasattr(bb, "cls"):
            return "deberta"
        if (
            hasattr(bb, "distilbert")
            and hasattr(bb, "vocab_transform")
            and hasattr(bb, "vocab_layer_norm")
            and hasattr(bb, "vocab_projector")
        ):
            return "distilbert"
        return "generic"

    def _encode_hidden(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run encoder body only (no lm_head, no all-layer hidden_states retention)."""
        bb = self.backbone
        kind = self._head_kind
        if kind == "modernbert":
            return bb.model(input_ids=input_ids, attention_mask=attention_mask)[0]
        if kind == "roberta":
            return bb.roberta(input_ids=input_ids, attention_mask=attention_mask)[0]
        if kind == "bert":
            return bb.bert(input_ids=input_ids, attention_mask=attention_mask)[0]
        if kind == "deberta":
            return bb.deberta(input_ids=input_ids, attention_mask=attention_mask)[0]
        if kind == "distilbert":
            return bb.distilbert(input_ids=input_ids, attention_mask=attention_mask)[0]
        out = bb(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        return out.hidden_states[-1]

    def _apply_lm_head(self, hidden: torch.Tensor) -> torch.Tensor:
        """Apply backbone LM head ONLY to sliced mask hidden states (*, H) -> (*, V)."""
        bb = self.backbone
        kind = self._head_kind
        if kind == "modernbert":
            return bb.decoder(bb.head(hidden))
        if kind == "roberta":
            return bb.lm_head(hidden)
        if kind in ("bert", "deberta"):
            return bb.cls(hidden)
        if kind == "distilbert":
            x = bb.activation(bb.vocab_transform(hidden))
            return bb.vocab_projector(bb.vocab_layer_norm(x))
        raise RuntimeError("Generic backbone does not support direct _apply_lm_head")

    def project_context(self, mask_hidden: torch.Tensor) -> torch.Tensor:
        """Hidden states at the mask (B, H) -> context vectors (B, proj_dim)."""
        head_dtype = self.ctx_proj[0].weight.dtype
        return F.normalize(self.ctx_proj(mask_hidden.to(head_dtype)).float(), p=2, dim=-1)

    def encode_context(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        mask_positions: torch.Tensor,
        slice_lm_head: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run backbone once and return (ctx_vec [B, proj_dim], mask_log_probs [B, V])."""
        if slice_lm_head and self._head_kind != "generic":
            last_hidden = self._encode_hidden(input_ids, attention_mask)  # (B, L, H)
            idx = mask_positions.view(-1, 1, 1).expand(-1, 1, last_hidden.size(-1))
            mask_h_backbone = last_hidden.gather(1, idx).squeeze(1)  # (B, H)
            ctx_vec = self.project_context(mask_h_backbone)
            mask_logits = self._apply_lm_head(mask_h_backbone).float()  # (B, V)
            mask_log_probs = F.log_softmax(mask_logits, dim=-1)
            return ctx_vec, mask_log_probs

        out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        last_hidden = out.hidden_states[-1]  # (B, L, H)
        bsz = input_ids.size(0)
        batch_idx = torch.arange(bsz, device=input_ids.device)
        ctx_vec = self.project_context(last_hidden[batch_idx, mask_positions])
        mask_logits = out.logits[batch_idx, mask_positions].float()  # (B, V)
        mask_log_probs = F.log_softmax(mask_logits, dim=-1)
        return ctx_vec, mask_log_probs

    def score_batch(
        self,
        ctx_vec: torch.Tensor,            # (B, D)
        typed_chars: torch.Tensor,        # (B, L_c)
        cand_chars: torch.Tensor,         # (B, K, L_c)
        cand_mlm_lp: torch.Tensor,        # (B, K)
        cand_channel_lp: torch.Tensor,    # (B, K)
        cand_freq_lp: torch.Tensor,       # (B, K)
        cand_edit_dist: torch.Tensor,     # (B, K)
        cand_phon: torch.Tensor,          # (B, K)
        cand_is_orig: torch.Tensor,       # (B, K)
        cand_is_known: torch.Tensor,      # (B, K)
        cand_mlm_delta: torch.Tensor,     # (B, K)  mlm_lp - orig_mlm_lp
    ) -> torch.Tensor:
        bsz, k, lc = cand_chars.shape
        head_dtype = self.fusion_head[0].weight.dtype
        typed_vec = self.char_encoder(typed_chars).float()  # (B, D)
        cand_vec = self.char_encoder(cand_chars.view(bsz * k, lc)).view(bsz, k, -1).float()  # (B, K, D)

        ctx_sim = (cand_vec * ctx_vec.float().unsqueeze(1)).sum(dim=-1) * self.ctx_scale.float()  # (B, K)
        typed_sim = (cand_vec * typed_vec.unsqueeze(1)).sum(dim=-1) * self.char_scale.float()  # (B, K)

        feats = torch.stack(
            [
                cand_mlm_lp / 5.0,
                ctx_sim / 5.0,
                typed_sim / 5.0,
                cand_channel_lp / 5.0,
                cand_freq_lp / 10.0,
                cand_edit_dist,
                cand_phon,
                cand_is_orig,
                cand_is_known,
                cand_mlm_delta / 5.0,
            ],
            dim=-1,
        ).to(head_dtype)  # (B, K, 10)
        residual = self.fusion_head(feats).squeeze(-1).float()  # (B, K)
        return cand_mlm_lp + cand_channel_lp + residual

    def forward_unified(
        self,
        input_ids: torch.Tensor,        # (B_rows, S)
        attention_mask: torch.Tensor,   # (B_rows, S)
        mask_positions: torch.Tensor,   # (B_rows, n_slots)
        typed_chars: torch.Tensor,      # (B_items, L_c)
        cand_chars: torch.Tensor,       # (B_items, K, L_c)
        gather_flat_row: torch.Tensor,  # (B_items, K, n_slots)
        gather_tok_id: torch.Tensor,    # (B_items, K, n_slots)
        gather_weight: torch.Tensor,    # (B_items, K, n_slots)
        cand_extra_pen: torch.Tensor,   # (B_items, K)
        cand_oov_f: torch.Tensor,       # (B_items, K) 1.0 for clamped OOV original else 0.0
        cand_feats: torch.Tensor,       # (B_items, K, 6): [ch, fr, ed, ph, orig, known]
        orig_idx: torch.Tensor,         # (B_items, 1)
        slice_lm_head: bool = True,
    ) -> torch.Tensor:
        """Unified single-pass forward scoring primary 1-mask AND all 2..4-mask rows + CharCNN + fusion head."""
        b_items = typed_chars.size(0)
        b_rows = input_ids.size(0)
        n_slots = mask_positions.size(1)

        if slice_lm_head and self._head_kind != "generic":
            last_hidden = self._encode_hidden(input_ids, attention_mask)  # (B_rows, S, H)
            h_dim = last_hidden.size(-1)
            idx = mask_positions.unsqueeze(-1).expand(b_rows, n_slots, h_dim)
            mh = last_hidden.gather(1, idx)  # (B_rows, n_slots, H)
            primary_h = mh[:b_items, 0, :]  # (B_items, H)
            ctx_vec = self.project_context(primary_h)
            logp = F.log_softmax(self._apply_lm_head(mh).float(), dim=-1)  # (B_rows, n_slots, V)
        else:
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
            last_hidden = out.hidden_states[-1]
            h_dim = last_hidden.size(-1)
            v_dim = out.logits.size(-1)
            idx_h = mask_positions.unsqueeze(-1).expand(b_rows, n_slots, h_dim)
            mh = last_hidden.gather(1, idx_h)
            primary_h = mh[:b_items, 0, :]
            ctx_vec = self.project_context(primary_h)
            idx_v = mask_positions.unsqueeze(-1).expand(b_rows, n_slots, v_dim)
            logp = F.log_softmax(out.logits.gather(1, idx_v).float(), dim=-1)

        flat_logp = logp.view(b_rows * n_slots, -1)  # (B_rows * n_slots, V)
        gathered = flat_logp[gather_flat_row, gather_tok_id]  # (B_items, K, n_slots)
        cand_mlm_lp = (gathered * gather_weight).sum(dim=-1) - cand_extra_pen
        cand_mlm_lp = cand_mlm_lp * (1.0 - cand_oov_f) + (-14.0) * cand_oov_f

        orig_mlm = cand_mlm_lp.gather(1, orig_idx)
        cand_mlm_delta = cand_mlm_lp - orig_mlm
        return self.score_batch(
            ctx_vec=ctx_vec,
            typed_chars=typed_chars,
            cand_chars=cand_chars,
            cand_mlm_lp=cand_mlm_lp,
            cand_channel_lp=cand_feats[:, :, 0],
            cand_freq_lp=cand_feats[:, :, 1],
            cand_edit_dist=cand_feats[:, :, 2],
            cand_phon=cand_feats[:, :, 3],
            cand_is_orig=cand_feats[:, :, 4],
            cand_is_known=cand_feats[:, :, 5],
            cand_mlm_delta=cand_mlm_delta,
        )


def _slice_packed_buffers(
    buf_i64: torch.Tensor,
    buf_f32: torch.Tensor,
    b_items: int,
    b_rows: int,
    seq_len: int,
    k_max: int,
    n_slots: int,
) -> Tuple[dict, dict]:
    """Slice 1D contiguous int64 and float32 buffers into zero-copy tensor views."""
    off = 0

    def take_i64(shape: Tuple[int, ...]) -> torch.Tensor:
        nonlocal off
        n = 1
        for d in shape:
            n *= d
        v = buf_i64[off : off + n].view(shape)
        off += n
        return v

    i64_views = {
        "input_ids": take_i64((b_rows, seq_len)),
        "attention_mask": take_i64((b_rows, seq_len)),
        "mask_positions": take_i64((b_rows, n_slots)),
        "typed_chars": take_i64((b_items, MAX_WORD_CHARS)),
        "cand_chars": take_i64((b_items, k_max, MAX_WORD_CHARS)),
        "gather_flat_row": take_i64((b_items, k_max, n_slots)),
        "gather_tok_id": take_i64((b_items, k_max, n_slots)),
        "orig_idx": take_i64((b_items, 1)),
    }

    foff = 0

    def take_f32(shape: Tuple[int, ...]) -> torch.Tensor:
        nonlocal foff
        n = 1
        for d in shape:
            n *= d
        v = buf_f32[foff : foff + n].view(shape)
        foff += n
        return v

    f32_views = {
        "gather_weight": take_f32((b_items, k_max, n_slots)),
        "cand_extra_pen": take_f32((b_items, k_max)),
        "cand_oov_f": take_f32((b_items, k_max)),
        "cand_feats": take_f32((b_items, k_max, 6)),
    }
    return i64_views, f32_views


def _packed_sizes(b_items: int, b_rows: int, seq_len: int, k_max: int, n_slots: int) -> Tuple[int, int]:
    n_i64 = (
        b_rows * seq_len * 2
        + b_rows * n_slots
        + b_items * MAX_WORD_CHARS
        + b_items * k_max * MAX_WORD_CHARS
        + b_items * k_max * n_slots * 2
        + b_items
    )
    n_f32 = (
        b_items * k_max * n_slots
        + b_items * k_max * 2
        + b_items * k_max * 6
    )
    return n_i64, n_f32


@dataclass
class _UnifiedGraphSlot:
    graph: torch.cuda.CUDAGraph
    b_items: int
    b_rows: int
    seq_len: int
    k_max: int
    n_slots: int
    gpu_i64: torch.Tensor
    gpu_f32: torch.Tensor
    cpu_i64: torch.Tensor
    cpu_f32: torch.Tensor
    np_i64: Dict[str, np.ndarray]
    np_f32: Dict[str, np.ndarray]
    logits: torch.Tensor


class TwoTowerScorer(BaseContextScorer):
    """Inference wrapper exposing a trained TwoTowerRankerModel as a BaseContextScorer."""

    is_joint_ranker = True  # Already incorporates channel + context + keep-prior!
    supports_batching = True
    MAX_CONTEXT_CHARS = 380
    MAX_SIDE_TOKENS = 120
    WORD_CACHE_SIZE = 10_000

    def __init__(
        self,
        checkpoint_dir: str,
        device: str = "cuda:0",
        slice_lm_head: bool = True,
        use_cuda_graphs: bool = True,
    ) -> None:
        super().__init__(checkpoint_dir, device)
        self.slice_lm_head = bool(slice_lm_head)
        self.fixed_shapes = needs_fixed_shapes(device)
        self.use_cuda_graphs = bool(use_cuda_graphs) and device.startswith("cuda") and torch.cuda.is_available()
        self._cuda_device_idx = int(device.split(":")[1]) if (device.startswith("cuda") and ":" in device) else 0

        t0 = time.perf_counter()
        ckpt = Path(checkpoint_dir)
        meta = json.loads((ckpt / "ranker_config.json").read_text(encoding="utf-8"))
        self.backbone_id = meta["backbone_id"]
        self.tokenizer = AutoTokenizer.from_pretrained(str(ckpt), local_files_only=True)
        if device.startswith("cuda"):
            load_dtype = torch.bfloat16
        elif device == "mps":
            load_dtype = torch.float16
        else:
            load_dtype = torch.float32
        backbone_cfg = None
        if (ckpt / "config.json").exists():
            backbone_cfg = AutoConfig.from_pretrained(str(ckpt), local_files_only=True)
        self.model = TwoTowerRankerModel(
            backbone_id=self.backbone_id,
            proj_dim=meta.get("proj_dim", 256),
            trust_remote_code=True,
            dtype=load_dtype,
            backbone_config=backbone_cfg,
        )
        state = load_two_tower_weights(ckpt, load_dtype=load_dtype)
        self.model.load_state_dict(state, strict=True)
        self.model.backbone.tie_weights()
        self.model.to(device=device, dtype=load_dtype).eval()
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        elif device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()
        self.load_time_s = time.perf_counter() - t0
        self.vram_mb = get_vram_mb(device)
        self.param_count_m = sum(p.numel() for p in self.model.parameters()) / 1e6

        self.mask_token = self.tokenizer.mask_token or "<mask>"
        self.mask_token_id = self.tokenizer.mask_token_id
        if self.mask_token_id is None:
            raise ValueError(f"Tokenizer in {ckpt} has no mask_token_id")
        self.pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        self._bos_ids = (
            [self.tokenizer.cls_token_id]
            if self.tokenizer.cls_token_id is not None
            else ([self.tokenizer.bos_token_id] if self.tokenizer.bos_token_id is not None else [])
        )
        self._eos_ids = (
            [self.tokenizer.sep_token_id]
            if self.tokenizer.sep_token_id is not None
            else ([self.tokenizer.eos_token_id] if self.tokenizer.eos_token_id is not None else [])
        )
        self._dummy_bos = self._bos_ids[0] if self._bos_ids else 1

        # Use Rust backend_tokenizer directly to skip Python wrapper overhead
        self._backend = getattr(self.tokenizer, "backend_tokenizer", None)
        if self._backend is not None:
            self._backend.no_truncation()
            self._backend.no_padding()

        sample_sp = self._encode_text(" the")
        sample_ns = self._encode_text("the")
        self.uses_space_prefix = (sample_sp != sample_ns) and len(sample_sp) == 1
        self._tok_cache: Dict[str, List[int]] = {}
        self._char_cache: Dict[str, np.ndarray] = {}

        # Alignment & calibration metadata from ranker_config.json (backward-compatible defaults for v0.1.0)
        self.multi_mask_exp = float(meta.get("multi_mask_exp", 0.65))
        self.oov_clamp_multi_only = bool(meta.get("oov_clamp_multi_only", False))
        self.logit_temperature = float(meta.get("logit_temperature", 1.0))
        if not math.isfinite(self.logit_temperature) or self.logit_temperature <= 0.0:
            raise ValueError(f"Invalid logit_temperature in {ckpt}: {self.logit_temperature}")
        self.calibrated_non_word_margin: Optional[float] = meta.get("calibrated_non_word_margin")
        self.calibrated_real_word_margin: Optional[float] = meta.get("calibrated_real_word_margin")

        self._unified_graphs: Dict[Tuple[int, int, int], _UnifiedGraphSlot] = {}
        self._graph_pool = None
        self._graphs_ready = False

    def _encode_text(self, text: str) -> List[int]:
        if not text:
            return []
        if self._backend is not None:
            return self._backend.encode(text, add_special_tokens=False).ids
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _encode_word(self, word: str, need_space: bool) -> List[int]:
        key = f"{' ' if need_space else ''}{word}"
        cached = self._tok_cache.get(key)
        if cached is not None:
            return cached
        if len(self._tok_cache) >= self.WORD_CACHE_SIZE:
            self._tok_cache.clear()
        ids = self._encode_text(key) or self._encode_text(word)
        self._tok_cache[key] = ids
        return ids

    def _encode_chars_np(self, word: str) -> np.ndarray:
        low = word.lower()
        cached = self._char_cache.get(low)
        if cached is not None:
            return cached
        if len(self._char_cache) >= self.WORD_CACHE_SIZE:
            self._char_cache.clear()
        arr = np.asarray(encode_word_chars(low), dtype=np.int64)
        self._char_cache[low] = arr
        return arr

    def _pick_graph_key(
        self, b_items: int, b_rows: int, seq_len: int, max_k: int, need_slots: int
    ) -> Optional[Tuple[int, int, int]]:
        if not self._graphs_ready or max_k > GRAPH_MAX_CANDS:
            return None
        for bi, br, s_buckets in GRAPH_BUCKET_SPECS:
            slot_n = 1 if br == bi else 4
            if b_items <= bi and b_rows <= br and slot_n >= need_slots:
                for sb in s_buckets:
                    if seq_len <= sb and (bi, br, sb) in self._unified_graphs:
                        return (bi, br, sb)
        return None

    def _capture_cuda_graphs(self) -> None:
        """Capture unified static-bucket CUDA Graphs (2 packed H2D copies, 1 replay, 1 D2H sync)."""
        if not self.use_cuda_graphs or self._graphs_ready or not self.slice_lm_head:
            return
        if self.model._head_kind == "generic":
            return

        dev = torch.device(self.device)
        k_max = GRAPH_MAX_CANDS

        try:
            with torch.cuda.device(self._cuda_device_idx), torch.inference_mode():
                pool = torch.cuda.graph_pool_handle()
                self._graph_pool = pool
                s_stream, cap_stream = _get_cuda_graph_streams(self._cuda_device_idx)
                s_stream.wait_stream(torch.cuda.current_stream(dev))

                for b_items, b_rows, seq_buckets in GRAPH_BUCKET_SPECS:
                    n_slots = 1 if b_rows == b_items else 4
                    for seq_len in seq_buckets:
                        n_i64, n_f32 = _packed_sizes(b_items, b_rows, seq_len, k_max, n_slots)
                        gpu_i64 = torch.zeros((n_i64,), dtype=torch.long, device=dev)
                        gpu_f32 = torch.zeros((n_f32,), dtype=torch.float32, device=dev)
                        cpu_i64 = torch.zeros((n_i64,), dtype=torch.long, pin_memory=True)
                        cpu_f32 = torch.zeros((n_f32,), dtype=torch.float32, pin_memory=True)

                        gi, gf = _slice_packed_buffers(gpu_i64, gpu_f32, b_items, b_rows, seq_len, k_max, n_slots)
                        ci, cf = _slice_packed_buffers(cpu_i64, cpu_f32, b_items, b_rows, seq_len, k_max, n_slots)

                        gi["input_ids"].fill_(self.pad_token_id)
                        gi["input_ids"][:, 0] = self._dummy_bos
                        gi["input_ids"][:, 1 : 1 + n_slots] = self.mask_token_id
                        gi["attention_mask"][:, : min(8, seq_len)] = 1
                        for s_i in range(n_slots):
                            gi["mask_positions"][:, s_i] = 1 + s_i
                        gf["gather_weight"][:, :, 0] = 1.0

                        with torch.cuda.stream(s_stream):
                            for _ in range(2):
                                self.model.forward_unified(
                                    gi["input_ids"],
                                    gi["attention_mask"],
                                    gi["mask_positions"],
                                    gi["typed_chars"],
                                    gi["cand_chars"],
                                    gi["gather_flat_row"],
                                    gi["gather_tok_id"],
                                    gf["gather_weight"],
                                    gf["cand_extra_pen"],
                                    gf["cand_oov_f"],
                                    gf["cand_feats"],
                                    gi["orig_idx"],
                                    slice_lm_head=True,
                                )
                        torch.cuda.current_stream(dev).wait_stream(s_stream)

                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, pool=pool, stream=cap_stream):
                            out_logits = self.model.forward_unified(
                                gi["input_ids"],
                                gi["attention_mask"],
                                gi["mask_positions"],
                                gi["typed_chars"],
                                gi["cand_chars"],
                                gi["gather_flat_row"],
                                gi["gather_tok_id"],
                                gf["gather_weight"],
                                gf["cand_extra_pen"],
                                gf["cand_oov_f"],
                                gf["cand_feats"],
                                gi["orig_idx"],
                                slice_lm_head=True,
                            )

                        self._unified_graphs[(b_items, b_rows, seq_len)] = _UnifiedGraphSlot(
                            graph=g,
                            b_items=b_items,
                            b_rows=b_rows,
                            seq_len=seq_len,
                            k_max=k_max,
                            n_slots=n_slots,
                            gpu_i64=gpu_i64,
                            gpu_f32=gpu_f32,
                            cpu_i64=cpu_i64,
                            cpu_f32=cpu_f32,
                            np_i64={k: v.numpy() for k, v in ci.items()},
                            np_f32={k: v.numpy() for k, v in cf.items()},
                            logits=out_logits,
                        )

                torch.cuda.synchronize(dev)
                self._graphs_ready = True
                self.vram_mb = get_vram_mb(self.device)
        except Exception:
            self._unified_graphs.clear()
            self._graph_pool = None
            self._graphs_ready = False

    def warmup(self) -> None:
        if self.use_cuda_graphs:
            self._capture_cuda_graphs()
        super().warmup()
        if self.device.startswith("cuda"):
            self.vram_mb = get_vram_mb(self.device)

    def unload(self) -> None:
        self._unified_graphs.clear()
        self._graph_pool = None
        self._graphs_ready = False
        super().unload()

    def _prepare_item(self, r: ScoreRequest) -> dict:
        left = r.text_before[-self.MAX_CONTEXT_CHARS :].rstrip(" ")
        right = r.text_after[: self.MAX_CONTEXT_CHARS].lstrip(" ")
        spaced = bool(left) and not left.endswith(("\n", "(", "[", '"', "'"))
        need_space = self.uses_space_prefix and spaced
        sep_r = " " if (right and right[0] not in ".,;:!?)]}'\"") else ""

        left_ids = self._encode_text(left)[-self.MAX_SIDE_TOKENS :]
        right_ids = self._encode_text(sep_r + right)[: self.MAX_SIDE_TOKENS] if right else []
        mask_pos = len(self._bos_ids) + len(left_ids)
        input_ids = self._bos_ids + left_ids + [self.mask_token_id] + right_ids + self._eos_ids

        cand_specs: List[Tuple[str, List[int], float]] = []
        multi_lens: List[int] = []
        multi_len_set = set()
        orig_idx = 0

        for idx_c, c in enumerate(r.candidates):
            if c.is_original:
                orig_idx = idx_c
            ids = self._encode_word(c.word, need_space)
            if c.is_original and not r.is_known:
                if self.oov_clamp_multi_only and len(ids) == 1:
                    cand_specs.append(("single", ids, 0.0))
                else:
                    cand_specs.append(("oov", [], 0.0))
                continue
            n_ids = len(ids)
            if n_ids == 0:
                cand_specs.append(("oov", [], 0.0))
            elif n_ids == 1:
                cand_specs.append(("single", ids, 0.0))
            elif 2 <= n_ids <= 4:
                cand_specs.append(("multi", ids, 0.0))
                if n_ids not in multi_len_set:
                    multi_len_set.add(n_ids)
                    multi_lens.append(n_ids)
            else:
                cand_specs.append(("single", ids[:1], 0.6 * max(0, n_ids - 1)))

        return {
            "left_ids": left_ids,
            "right_ids": right_ids,
            "input_ids": input_ids,
            "mask_pos": mask_pos,
            "target_word": r.target_word,
            "candidates": r.candidates,
            "is_known": r.is_known,
            "cand_specs": cand_specs,
            "multi_lens": multi_lens,
            "orig_idx": orig_idx,
        }

    def _fill_packed_numpy(
        self,
        valid_items: List[dict],
        row_seqs: List[List[int]],
        row_mpos: List[List[int]],
        item_multi_row_map: List[Dict[int, int]],
        np_i64: Dict[str, np.ndarray],
        np_f32: Dict[str, np.ndarray],
        b_rows_pad: int,
        n_slots: int,
    ) -> None:
        """Fill contiguous pinned numpy buffers with primary + multi-token rows & candidate gather specs."""
        ids_arr = np_i64["input_ids"]
        attn_arr = np_i64["attention_mask"]
        mpos_arr = np_i64["mask_positions"]
        tc_arr = np_i64["typed_chars"]
        cc_arr = np_i64["cand_chars"]
        grow_arr = np_i64["gather_flat_row"]
        gtok_arr = np_i64["gather_tok_id"]
        orig_arr = np_i64["orig_idx"]

        gw_arr = np_f32["gather_weight"]
        pen_arr = np_f32["cand_extra_pen"]
        oov_arr = np_f32["cand_oov_f"]
        feats_arr = np_f32["cand_feats"]

        ids_arr.fill(self.pad_token_id)
        attn_arr.fill(0)
        mpos_arr.fill(0)
        tc_arr.fill(0)
        cc_arr.fill(0)
        grow_arr.fill(0)
        gtok_arr.fill(0)
        orig_arr.fill(0)
        gw_arr.fill(0.0)
        pen_arr.fill(0.0)
        oov_arr.fill(0.0)
        feats_arr.fill(0.0)

        n_rows = len(row_seqs)
        for r in range(n_rows):
            seq = row_seqs[r]
            slen = len(seq)
            ids_arr[r, :slen] = seq
            attn_arr[r, :slen] = 1
            for s_i, mp in enumerate(row_mpos[r]):
                mpos_arr[r, s_i] = mp

        # Valid dummy tokens in padded rows (so SDPA never sees all-zero attention mask)
        for r in range(n_rows, b_rows_pad):
            ids_arr[r, 0] = self._dummy_bos
            ids_arr[r, 1] = self.mask_token_id
            attn_arr[r, 0] = 1
            attn_arr[r, 1] = 1
            mpos_arr[r, 0] = 1

        exp = self.multi_mask_exp
        for r, (it, mrow_map) in enumerate(zip(valid_items, item_multi_row_map)):
            tc_arr[r] = self._encode_chars_np(it["target_word"])
            orig_arr[r, 0] = it["orig_idx"]
            cands: List[Candidate] = it["candidates"]
            ik_f = 1.0 if it["is_known"] else 0.0
            base_primary_slot = r * n_slots

            for k_i, (c, (kind, tids, extra_pen)) in enumerate(zip(cands, it["cand_specs"])):
                cc_arr[r, k_i] = self._encode_chars_np(c.word)
                feats_arr[r, k_i, 0] = c.channel_logp
                feats_arr[r, k_i, 1] = c.freq_logp
                feats_arr[r, k_i, 2] = c.edit_dist
                feats_arr[r, k_i, 3] = 1.0 if c.phonetic_match else 0.0
                feats_arr[r, k_i, 4] = 1.0 if c.is_original else 0.0
                feats_arr[r, k_i, 5] = ik_f

                if kind == "oov":
                    oov_arr[r, k_i] = 1.0
                elif kind == "single":
                    grow_arr[r, k_i, 0] = base_primary_slot
                    gtok_arr[r, k_i, 0] = tids[0]
                    gw_arr[r, k_i, 0] = 1.0
                    pen_arr[r, k_i] = extra_pen
                else:  # multi (2..4 subwords)
                    tlen = len(tids)
                    mrow = mrow_map[tlen]
                    inv_denom = 1.0 / (tlen ** exp)
                    base_m = mrow * n_slots
                    for j, tid in enumerate(tids):
                        grow_arr[r, k_i, j] = base_m + j
                        gtok_arr[r, k_i, j] = tid
                        gw_arr[r, k_i, j] = inv_denom

    @torch.inference_mode()
    def score_requests(self, requests: Sequence[ScoreRequest]) -> List[Dict[str, float]]:
        """Score a batch of ScoreRequests (1-mask + all 2..4-mask rows) in ONE unified pass."""
        if not requests:
            return []

        outputs: List[Optional[Dict[str, float]]] = [None] * len(requests)
        non_empty_indices: List[int] = []
        valid_items: List[dict] = []
        for idx, r in enumerate(requests):
            if not r.candidates:
                outputs[idx] = {}
            else:
                non_empty_indices.append(idx)
                valid_items.append(self._prepare_item(r))

        if not valid_items:
            return [o if o is not None else {} for o in outputs]

        b_items = len(valid_items)

        # Rows 0..b_items-1 are primary 1-mask sequences; rows b_items..b_rows-1 are multi-mask sequences
        row_seqs: List[List[int]] = [it["input_ids"] for it in valid_items]
        row_mpos: List[List[int]] = [[it["mask_pos"]] for it in valid_items]
        item_multi_row_map: List[Dict[int, int]] = []

        for it in valid_items:
            mrow_map: Dict[int, int] = {}
            st = it["mask_pos"]
            for tlen in it["multi_lens"]:
                mseq = self._bos_ids + it["left_ids"] + [self.mask_token_id] * tlen + it["right_ids"] + self._eos_ids
                mrow_map[tlen] = len(row_seqs)
                row_seqs.append(mseq)
                row_mpos.append([st + j for j in range(tlen)])
            item_multi_row_map.append(mrow_map)

        b_rows = len(row_seqs)
        max_seq = max(len(s) for s in row_seqs)
        max_k = max(len(it["candidates"]) for it in valid_items)
        need_slots = 1 if b_rows == b_items else 4
        gkey = self._pick_graph_key(b_items, b_rows, max_seq, max_k, need_slots)

        if gkey is not None:
            slot = self._unified_graphs[gkey]
            self._fill_packed_numpy(
                valid_items,
                row_seqs,
                row_mpos,
                item_multi_row_map,
                slot.np_i64,
                slot.np_f32,
                slot.b_rows,
                slot.n_slots,
            )
            with torch.cuda.device(self._cuda_device_idx):
                slot.gpu_i64.copy_(slot.cpu_i64, non_blocking=True)
                slot.gpu_f32.copy_(slot.cpu_f32, non_blocking=True)
                slot.graph.replay()
                logits_cpu = slot.logits[:b_items, :max_k].tolist()
        else:
            n_slots = need_slots
            if self.fixed_shapes:
                b_items, b_rows = round_up_count(b_items), round_up_count(b_rows)
                max_seq, max_k = round_up_length(max_seq), round_up_candidates(max_k)
            n_i64, n_f32 = _packed_sizes(b_items, b_rows, max_seq, max_k, n_slots)
            cpu_i64 = torch.empty((n_i64,), dtype=torch.long)
            cpu_f32 = torch.empty((n_f32,), dtype=torch.float32)
            ci, cf = _slice_packed_buffers(cpu_i64, cpu_f32, b_items, b_rows, max_seq, max_k, n_slots)
            self._fill_packed_numpy(
                valid_items,
                row_seqs,
                row_mpos,
                item_multi_row_map,
                {k: v.numpy() for k, v in ci.items()},
                {k: v.numpy() for k, v in cf.items()},
                b_rows,
                n_slots,
            )
            if self.device != "cpu":
                dev_i64 = cpu_i64.to(self.device)
                dev_f32 = cpu_f32.to(self.device)
            else:
                dev_i64 = cpu_i64
                dev_f32 = cpu_f32
            di, df = _slice_packed_buffers(dev_i64, dev_f32, b_items, b_rows, max_seq, max_k, n_slots)
            logits = self.model.forward_unified(
                di["input_ids"],
                di["attention_mask"],
                di["mask_positions"],
                di["typed_chars"],
                di["cand_chars"],
                di["gather_flat_row"],
                di["gather_tok_id"],
                df["gather_weight"],
                df["cand_extra_pen"],
                df["cand_oov_f"],
                df["cand_feats"],
                di["orig_idx"],
                slice_lm_head=self.slice_lm_head,
            )
            logits_cpu = logits.tolist()

        inv_temp = 1.0 / self.logit_temperature if self.logit_temperature != 1.0 else 1.0
        for req_idx, it, row_scores in zip(non_empty_indices, valid_items, logits_cpu):
            cands = it["candidates"]
            if inv_temp != 1.0:
                outputs[req_idx] = {c.word: float(row_scores[i]) * inv_temp for i, c in enumerate(cands)}
            else:
                outputs[req_idx] = {c.word: float(row_scores[i]) for i, c in enumerate(cands)}
        return [o if o is not None else {} for o in outputs]

    def score_rich_candidates(
        self,
        text_before: str,
        target_word: str,
        text_after: str,
        candidates: List[Candidate],
        is_known: bool,
    ) -> Dict[str, float]:
        """Backward-compatible single-word rich candidate scorer."""
        return self.score_requests([ScoreRequest(text_before, target_word, text_after, candidates, is_known)])[0]

    def score_candidates(
        self,
        text_before: str,
        target_word: str,
        text_after: str,
        candidates: List[str],
    ) -> Dict[str, float]:
        # Fallback if called without rich Candidate metadata
        dummy = [
            Candidate(
                word=w,
                channel_logp=0.0 if w.lower() == target_word.lower() else -2.0,
                freq_logp=-8.0,
                edit_dist=0.0 if w.lower() == target_word.lower() else 1.0,
                phonetic_match=False,
                is_original=(w.lower() == target_word.lower()),
                source="fallback",
            )
            for w in candidates
        ]
        return self.score_requests([ScoreRequest(text_before, target_word, text_after, dummy, is_known=False)])[0]
