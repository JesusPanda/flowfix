"""Two-Tower Context + Character Autocorrect Ranker (built on Ettin / ModernBERT encoders)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForMaskedLM, AutoTokenizer

from engine.candidates import Candidate
from engine.scorers import BaseContextScorer, free_gpu_memory, get_vram_mb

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
            self.backbone = AutoModelForMaskedLM.from_config(backbone_config)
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
        head_dtype = self.ctx_proj[0].weight.dtype
        mask_h = last_hidden[batch_idx, mask_positions].to(head_dtype)  # (B, H)
        ctx_vec = F.normalize(self.ctx_proj(mask_h).float(), p=2, dim=-1)  # (B, D)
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
        # Residual connection around strong calibrated base score for rock-solid convergence
        return cand_mlm_lp + cand_channel_lp + residual


class TwoTowerScorer(BaseContextScorer):
    """Inference wrapper exposing a trained TwoTowerRankerModel as a BaseContextScorer."""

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

        self.mask_token = self.tokenizer.mask_token or "<mask>"
        self.mask_token_id = self.tokenizer.mask_token_id
        sample_sp = self.tokenizer.encode(" hello", add_special_tokens=False)
        sample_ns = self.tokenizer.encode("hello", add_special_tokens=False)
        self.uses_space_prefix = (sample_sp != sample_ns) and len(sample_sp) == 1
        self._tok_cache: Dict[str, List[int]] = {}
        self.is_joint_ranker = True  # Already incorporates channel + context + keep-prior!

    def _encode_word(self, word: str, need_space: bool) -> List[int]:
        key = f"{' ' if need_space else ''}{word}"
        cached = self._tok_cache.get(key)
        if cached is not None:
            return cached
        ids = self.tokenizer.encode(key, add_special_tokens=False) or self.tokenizer.encode(word, add_special_tokens=False)
        self._tok_cache[key] = ids
        return ids

    @torch.inference_mode()
    def score_rich_candidates(
        self,
        text_before: str,
        target_word: str,
        text_after: str,
        candidates: List[Candidate],
        is_known: bool,
    ) -> Dict[str, float]:
        left = text_before[-380:].rstrip(" ")
        right = text_after[:380].lstrip(" ")
        need_space = self.uses_space_prefix and (len(left) > 0 and not left.endswith(("\n", "(", "[", '"', "'")))
        sep_l = " " if (left and not left.endswith(("\n", "(", "[", '"', "'"))) else ""
        sep_r = " " if (right and right[0] not in ".,;:!?)]}'\"") else ""

        masked_text = f"{left}{sep_l}{self.mask_token}{sep_r}{right}"
        enc = self.tokenizer(masked_text, return_tensors="pt", truncation=True, max_length=256)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        mask_pos = (enc["input_ids"][0] == self.mask_token_id).nonzero(as_tuple=True)[0]
        if len(mask_pos) == 0:
            return {c.word: c.channel_logp for c in candidates}
        m_idx = mask_pos[0:1]

        ctx_vec, mask_lp = self.model.encode_context(enc["input_ids"], enc["attention_mask"], m_idx)

        # Gather MLM log-prob per candidate:
        # - Single-token candidates: instant lookup from the 1-mask forward pass.
        # - Multi-token valid candidates (e.g. "don't", "I'm", "it's", "every time", "compromising"):
        #   true multi-mask scoring (one fast batched pass per distinct token length) so contractions
        #   and longer words are NEVER penalized for splitting into 2 subwords!
        # - Unknown non-word originals: OOV floor so accidental subword prefixes (e.g. "com" in "comprosoming")
        #   never beat genuine words.
        mlm_lps: List[float] = [-14.0] * len(candidates)
        multi_by_len: Dict[int, List[Tuple[int, List[int]]]] = {}
        for idx_c, c in enumerate(candidates):
            if c.is_original and not is_known:
                mlm_lps[idx_c] = -14.0
                continue
            ids = self._encode_word(c.word, need_space)
            if len(ids) == 1:
                mlm_lps[idx_c] = float(mask_lp[0, ids[0]].item())
            elif 2 <= len(ids) <= 4:
                multi_by_len.setdefault(len(ids), []).append((idx_c, ids))
            else:
                mlm_lps[idx_c] = float(mask_lp[0, ids[0]].item()) - 0.6 * max(0, len(ids) - 1)

        if multi_by_len:
            left_ids = self.tokenizer.encode(left, add_special_tokens=False)[-110:]
            right_ids = self.tokenizer.encode((sep_r + right) if right else "", add_special_tokens=False)[:110]
            bos = [self.tokenizer.cls_token_id] if self.tokenizer.cls_token_id is not None else ([self.tokenizer.bos_token_id] if self.tokenizer.bos_token_id is not None else [])
            eos = [self.tokenizer.sep_token_id] if self.tokenizer.sep_token_id is not None else ([self.tokenizer.eos_token_id] if self.tokenizer.eos_token_id is not None else [])
            for tok_len, group in multi_by_len.items():
                seq = bos + left_ids + [self.mask_token_id] * tok_len + right_ids + eos
                start_pos = len(bos) + len(left_ids)
                m_input = torch.tensor([seq], dtype=torch.long, device=self.device)
                m_attn = torch.ones_like(m_input)
                m_logits = self.model.backbone(input_ids=m_input, attention_mask=m_attn).logits[0].float()
                m_logp = F.log_softmax(m_logits[start_pos : start_pos + tok_len], dim=-1)
                for idx_c, ids in group:
                    lp = sum(float(m_logp[j, tid].item()) for j, tid in enumerate(ids))
                    mlm_lps[idx_c] = lp / (tok_len ** 0.65)

        orig_mlm = mlm_lps[0]
        for i, c in enumerate(candidates):
            if c.is_original:
                orig_mlm = mlm_lps[i]
                break

        k = len(candidates)
        typed_chars = torch.tensor([encode_word_chars(target_word)], dtype=torch.long, device=self.device)
        cand_chars = torch.tensor([[encode_word_chars(c.word) for c in candidates]], dtype=torch.long, device=self.device)
        t_mlm = torch.tensor([mlm_lps], dtype=torch.float32, device=self.device)
        t_ch = torch.tensor([[c.channel_logp for c in candidates]], dtype=torch.float32, device=self.device)
        t_fr = torch.tensor([[c.freq_logp for c in candidates]], dtype=torch.float32, device=self.device)
        t_ed = torch.tensor([[c.edit_dist for c in candidates]], dtype=torch.float32, device=self.device)
        t_ph = torch.tensor([[1.0 if c.phonetic_match else 0.0 for c in candidates]], dtype=torch.float32, device=self.device)
        t_or = torch.tensor([[1.0 if c.is_original else 0.0 for c in candidates]], dtype=torch.float32, device=self.device)
        t_kn = torch.tensor([[1.0 if is_known else 0.0] * k], dtype=torch.float32, device=self.device)
        t_dl = torch.tensor([[lp - orig_mlm for lp in mlm_lps]], dtype=torch.float32, device=self.device)

        logits = self.model.score_batch(
            ctx_vec, typed_chars, cand_chars, t_mlm, t_ch, t_fr, t_ed, t_ph, t_or, t_kn, t_dl
        )[0]
        return {c.word: float(logits[i].item()) for i, c in enumerate(candidates)}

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
        return self.score_rich_candidates(text_before, target_word, text_after, dummy, is_known=False)
