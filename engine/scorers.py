"""GPU-accelerated Masked LM context scorer and device memory helpers."""

from __future__ import annotations

import gc
import time
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForMaskedLM, AutoTokenizer


def get_vram_mb(device: str) -> float:
    if device.startswith("cuda") and torch.cuda.is_available():
        idx = int(device.split(":")[1]) if ":" in device else 0
        return torch.cuda.memory_allocated(idx) / (1024.0 * 1024.0)
    if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "current_allocated_memory"):
        return torch.mps.current_allocated_memory() / (1024.0 * 1024.0)
    return 0.0


def free_gpu_memory(device: str) -> None:
    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        idx = int(device.split(":")[1]) if ":" in device else 0
        with torch.cuda.device(idx):
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()
        if hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()


class BaseContextScorer(ABC):
    """Unified interface: returns log-likelihood / compatibility score per candidate word."""

    def __init__(self, model_id: str, device: str = "cuda:0") -> None:
        self.model_id = model_id
        self.device = device
        self.load_time_s: float = 0.0
        self.vram_mb: float = 0.0
        self.param_count_m: float = 0.0

    @abstractmethod
    def score_candidates(
        self,
        text_before: str,
        target_word: str,
        text_after: str,
        candidates: List[str],
    ) -> Dict[str, float]:
        """Return a dict mapping each candidate string -> context log-score."""

    def warmup(self) -> None:
        self.score_candidates(
            "I want to fix every misspelled",
            "world",
            "in this sentence quickly.",
            ["world", "word", "work"],
        )
        if self.device.startswith("cuda"):
            torch.cuda.synchronize(self.device)
        elif self.device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()

    def unload(self) -> None:
        for attr in ("model", "tokenizer"):
            if hasattr(self, attr):
                delattr(self, attr)
        free_gpu_memory(self.device)


class MLMScorer(BaseContextScorer):
    """Fallback off-the-shelf bidirectional MLM scorer (Ettin / RoBERTa) when no fine-tuned
    Two-Tower checkpoint is present locally."""

    def __init__(
        self,
        model_id: str,
        device: str = "cuda:0",
        trust_remote_code: bool = False,
        dtype: Optional[torch.dtype] = None,
        max_context_chars: int = 420,
    ) -> None:
        super().__init__(model_id, device)
        self.max_context_chars = max_context_chars
        t0 = time.perf_counter()
        if dtype is None:
            dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        self.model = AutoModelForMaskedLM.from_pretrained(
            model_id,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
            use_kernels=False,
        )
        self.model.to(device).eval()
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        self.load_time_s = time.perf_counter() - t0
        self.vram_mb = get_vram_mb(device)
        self.param_count_m = sum(p.numel() for p in self.model.parameters()) / 1e6

        self.mask_token = self.tokenizer.mask_token or "<mask>"
        self.mask_token_id = self.tokenizer.mask_token_id
        sample_ids = self.tokenizer.encode(" hello", add_special_tokens=False)
        sample_ids_nospace = self.tokenizer.encode("hello", add_special_tokens=False)
        self.uses_space_prefix = (sample_ids != sample_ids_nospace) and len(sample_ids) == 1
        self._tok_cache: Dict[str, List[int]] = {}

    def _encode_candidate(self, word: str, need_leading_space: bool) -> List[int]:
        key = f"{' ' if need_leading_space else ''}{word}"
        cached = self._tok_cache.get(key)
        if cached is not None:
            return cached
        ids = self.tokenizer.encode(key, add_special_tokens=False) or self.tokenizer.encode(word, add_special_tokens=False)
        self._tok_cache[key] = ids
        return ids

    @torch.inference_mode()
    def score_candidates(
        self,
        text_before: str,
        target_word: str,
        text_after: str,
        candidates: List[str],
    ) -> Dict[str, float]:
        left = text_before[-self.max_context_chars :]
        right = text_after[: self.max_context_chars]
        need_space = self.uses_space_prefix and (len(left) > 0 and not left.endswith(("\n", "(", "[", '"', "'")))
        left_clean = left.rstrip(" ")
        right_clean = right.lstrip(" ")
        sep_l = " " if (left_clean and not left_clean.endswith(("\n", "(", "[", '"', "'"))) else ""
        sep_r = " " if (right_clean and right_clean[0] not in ".,;:!?)]}'\"") else ""

        single_cands: List[Tuple[str, int]] = []
        multi_cands: List[Tuple[str, List[int]]] = []
        for c in candidates:
            ids = self._encode_candidate(c, need_space)
            if len(ids) == 1:
                single_cands.append((c, ids[0]))
            elif len(ids) > 1:
                multi_cands.append((c, ids))

        scores: Dict[str, float] = {}

        if single_cands:
            masked_text = f"{left_clean}{sep_l}{self.mask_token}{sep_r}{right_clean}"
            enc = self.tokenizer(masked_text, return_tensors="pt", truncation=True, max_length=256)
            enc = {k: v.to(self.device) for k, v in enc.items()}
            mask_positions = (enc["input_ids"][0] == self.mask_token_id).nonzero(as_tuple=True)[0]
            if len(mask_positions) > 0:
                m_idx = int(mask_positions[0].item())
                logits = self.model(**enc).logits[0, m_idx].float()
                log_probs = F.log_softmax(logits, dim=-1)
                for c, tid in single_cands:
                    scores[c] = float(log_probs[tid].item())
            else:
                for c, _ in single_cands:
                    scores[c] = -15.0

        if multi_cands:
            by_len: Dict[int, List[Tuple[str, List[int]]]] = {}
            for c, ids in multi_cands:
                if len(ids) <= 4:
                    by_len.setdefault(len(ids), []).append((c, ids))
                else:
                    scores[c] = -14.0

            for tok_len, group in by_len.items():
                left_ids = self.tokenizer.encode(left_clean, add_special_tokens=False)[-110:]
                right_ids = self.tokenizer.encode((sep_r + right_clean) if right_clean else "", add_special_tokens=False)[:110]
                bos = [self.tokenizer.cls_token_id] if self.tokenizer.cls_token_id is not None else ([self.tokenizer.bos_token_id] if self.tokenizer.bos_token_id is not None else [])
                eos = [self.tokenizer.sep_token_id] if self.tokenizer.sep_token_id is not None else ([self.tokenizer.eos_token_id] if self.tokenizer.eos_token_id is not None else [])
                seq = bos + left_ids + [self.mask_token_id] * tok_len + right_ids + eos
                start_pos = len(bos) + len(left_ids)

                input_ids = torch.tensor([seq], dtype=torch.long, device=self.device)
                attn_mask = torch.ones_like(input_ids)
                logits = self.model(input_ids=input_ids, attention_mask=attn_mask).logits[0].float()
                log_probs = F.log_softmax(logits[start_pos : start_pos + tok_len], dim=-1)
                for c, ids in group:
                    lp = sum(float(log_probs[i, tid].item()) for i, tid in enumerate(ids))
                    scores[c] = lp / (tok_len ** 0.65)

        return scores
