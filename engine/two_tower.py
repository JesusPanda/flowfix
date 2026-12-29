"""Two-Tower Context + Character Autocorrect Ranker (built on Ettin / ModernBERT encoders)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForMaskedLM, AutoTokenizer

try:
    from transformers.initialization import no_init_weights
except ImportError:  # Other transformers versions: load the same weights, only slower
    from contextlib import nullcontext as no_init_weights

from engine.candidates import Candidate
from engine.scorers import BaseContextScorer, MaskedLMRunner, ScoreRequest, get_vram_mb

# Printable ASCII character vocabulary (0=PAD, 1=UNK, 2..97=ASCII 32..127)
CHAR_VOCAB_SIZE = 98
MAX_WORD_CHARS = 24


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
    - Backbone bidirectional MLM encoder (e.g. Ettin-32M / 68M) producing contextual hidden state + MLM logits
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
            # because 100% of weights are loaded from two_tower_weights.pt immediately after!
            # Skipping the random initialization of weights that are about to be replaced saves about a second.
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

    def encode_context(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        mask_positions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run backbone once and return (ctx_vec [B, proj_dim], mask_log_probs [B, V])."""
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

    def project_context(self, mask_hidden: torch.Tensor) -> torch.Tensor:
        """Hidden states at the mask (B, H) -> context vectors (B, proj_dim)."""
        head_dtype = self.ctx_proj[0].weight.dtype
        return F.normalize(self.ctx_proj(mask_hidden.to(head_dtype)).float(), p=2, dim=-1)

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
        # Residual connection around strong calibrated base score for rock-solid convergence
        return cand_mlm_lp + cand_channel_lp + residual


class TwoTowerScorer(BaseContextScorer):
    """Inference wrapper exposing a trained TwoTowerRankerModel as a BaseContextScorer."""

    is_joint_ranker = True  # Already incorporates channel + context + keep-prior!
    supports_batching = True
    MAX_CONTEXT_CHARS = 380
    # Log-prob given to a typed non-word instead of whatever its subwords would score
    UNKNOWN_ORIGINAL_LOGP = -14.0

    def __init__(
        self,
        checkpoint_dir: str,
        device: str = "cuda:0",
    ) -> None:
        super().__init__(checkpoint_dir, device)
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
        state = torch.load(ckpt / "two_tower_weights.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(device=device, dtype=load_dtype).eval()
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        elif device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()
        self.load_time_s = time.perf_counter() - t0
        self.vram_mb = get_vram_mb(device)
        self.param_count_m = sum(p.numel() for p in self.model.parameters()) / 1e6

        self.runner = MaskedLMRunner(self.model.backbone, self.tokenizer, device, self.MAX_CONTEXT_CHARS)

    @torch.inference_mode()
    def score_requests(self, requests: Sequence[ScoreRequest]) -> List[Dict[str, float]]:
        context = self.runner.score(requests, unknown_original_logp=self.UNKNOWN_ORIGINAL_LOGP)

        # Pad every request to the same number of candidates. The padding is scored too, and then ignored.
        width = context.candidate_logp.size(1)
        no_chars = [0] * MAX_WORD_CHARS
        chars: List[List[List[int]]] = []
        feats: List[List[List[float]]] = []
        original: List[int] = []
        for r in requests:
            gap = width - len(r.candidates)
            chars.append([encode_word_chars(c.word) for c in r.candidates] + [no_chars] * gap)
            known = 1.0 if r.is_known else 0.0
            feats.append(
                [
                    [c.channel_logp, c.freq_logp, c.edit_dist, float(c.phonetic_match), float(c.is_original), known]
                    for c in r.candidates
                ]
                + [[0.0] * 6] * gap
            )
            original.append(next((i for i, c in enumerate(r.candidates) if c.is_original), 0))

        def on_device(values, dtype: torch.dtype) -> torch.Tensor:
            return torch.tensor(values, dtype=dtype, device=self.device)

        channel, freq, edit, phonetic, is_original, is_known = on_device(feats, torch.float32).unbind(-1)
        mlm = context.candidate_logp
        logits = self.model.score_batch(
            ctx_vec=self.model.project_context(context.mask_hidden),
            typed_chars=on_device([encode_word_chars(r.target_word) for r in requests], torch.long),
            cand_chars=on_device(chars, torch.long),
            cand_mlm_lp=mlm,
            cand_channel_lp=channel,
            cand_freq_lp=freq,
            cand_edit_dist=edit,
            cand_phon=phonetic,
            cand_is_orig=is_original,
            cand_is_known=is_known,
            cand_mlm_delta=mlm - mlm.gather(1, on_device(original, torch.long).unsqueeze(1)),
        ).tolist()
        return [
            {c.word: row[i] if found else c.channel_logp for i, c in enumerate(r.candidates)}
            for r, row, found in zip(requests, logits, context.has_mask)
        ]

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
