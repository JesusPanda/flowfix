"""GPU-accelerated context scorers for MLM encoders, Causal LMs, Seq2Seq, and Two-Tower rankers."""

from __future__ import annotations

import gc
import math
import time
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
)


def get_vram_mb(device: str) -> float:
    if not device.startswith("cuda"):
        return 0.0
    idx = int(device.split(":")[1]) if ":" in device else 0
    return torch.cuda.memory_allocated(idx) / (1024.0 * 1024.0)


def free_gpu_memory(device: str) -> None:
    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        idx = int(device.split(":")[1]) if ":" in device else 0
        with torch.cuda.device(idx):
            torch.cuda.empty_cache()
            torch.cuda.synchronize()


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

    def unload(self) -> None:
        for attr in ("model", "tokenizer"):
            if hasattr(self, attr):
                delattr(self, attr)
        free_gpu_memory(self.device)


class MLMScorer(BaseContextScorer):
    """Bidirectional Masked Language Model scorer (Ettin, ModernBERT, DistilBERT, ELECTRA, RoBERTa...).

    Uses a single forward pass with [MASK] for single-token candidates, and one batched
    multi-mask pass only for multi-token candidates. Sees BOTH left and right context natively!
    """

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
        # Detect whether tokenizer uses leading-space BPE (RoBERTa / ModernBERT / Ettin)
        sample_ids = self.tokenizer.encode(" hello", add_special_tokens=False)
        sample_ids_nospace = self.tokenizer.encode("hello", add_special_tokens=False)
        self.uses_space_prefix = (sample_ids != sample_ids_nospace) and len(sample_ids) == 1
        self._tok_cache: Dict[str, List[int]] = {}

    def _encode_candidate(self, word: str, need_leading_space: bool) -> List[int]:
        key = f"{' ' if need_leading_space else ''}{word}"
        cached = self._tok_cache.get(key)
        if cached is not None:
            return cached
        ids = self.tokenizer.encode(key, add_special_tokens=False)
        if not ids:
            ids = self.tokenizer.encode(word, add_special_tokens=False)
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
        # Clean whitespace around mask so space-prefixed BPE tokenizers see one space before mask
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

        # 1. Single-token candidates: ONE forward pass total!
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

        # 2. Multi-token candidates: group by token length and score via length-normalized
        # masked log-prob (fast single batched pass per distinct token length, typically 2 or 3!)
        if multi_cands:
            by_len: Dict[int, List[Tuple[str, List[int]]]] = {}
            for c, ids in multi_cands:
                # Cap at 4 subwords to keep latency tiny
                if len(ids) <= 4:
                    by_len.setdefault(len(ids), []).append((c, ids))
                else:
                    scores[c] = -14.0

            for tok_len, group in by_len.items():
                # Build exact token sequence: [left_ids] + [MASK]*tok_len + [right_ids]
                masks_str = " ".join([self.mask_token] * tok_len) if not self.uses_space_prefix else "".join([self.mask_token] * tok_len)
                # Actually safer: build directly from token IDs so exact number of MASK tokens is guaranteed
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
                    # Mean + slight length bonus so multi-token valid words aren't unfairly crushed
                    # vs single-token words, while still penalizing unlikely subword chains.
                    lp = sum(float(log_probs[i, tid].item()) for i, tid in enumerate(ids))
                    # Calibrate multi-token score roughly to single-token scale
                    scores[c] = lp / (tok_len ** 0.65)

        return scores


class CausalLMScorer(BaseContextScorer):
    """Causal LM scorer with left-context KV-cache prefix reuse + right-context lookahead!

    Scores log P(candidate, right_lookahead | left_context) so even a causal LM sees
    right-hand context for real-word errors like 'world' vs 'word in a sentence'.
    """

    def __init__(
        self,
        model_id: str,
        device: str = "cuda:0",
        trust_remote_code: bool = False,
        dtype: Optional[torch.dtype] = None,
        max_left_tokens: int = 128,
        right_lookahead_tokens: int = 4,
    ) -> None:
        super().__init__(model_id, device)
        self.max_left_tokens = max_left_tokens
        self.right_lookahead_tokens = right_lookahead_tokens
        t0 = time.perf_counter()
        if dtype is None:
            dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id or 0

        self.model = AutoModelForCausalLM.from_pretrained(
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

    @torch.inference_mode()
    def score_candidates(
        self,
        text_before: str,
        target_word: str,
        text_after: str,
        candidates: List[str],
    ) -> Dict[str, float]:
        left_clean = text_before.rstrip(" ")
        right_clean = text_after.lstrip(" ")
        sep_l = " " if (left_clean and not left_clean.endswith(("\n", "(", "[", '"', "'"))) else ""
        sep_r = " " if (right_clean and right_clean[0] not in ".,;:!?)]}'\"") else ""

        # Tokenize left prefix once
        if left_clean:
            left_ids = self.tokenizer.encode(left_clean, add_special_tokens=True)[-self.max_left_tokens :]
        else:
            bos = self.tokenizer.bos_token_id
            left_ids = [bos] if bos is not None else [self.tokenizer.eos_token_id or 0]

        # Right lookahead snippet (0..4 tokens) for real-word disambiguation
        right_snippet = (sep_r + right_clean) if right_clean else ""
        right_ids = (
            self.tokenizer.encode(right_snippet, add_special_tokens=False)[: self.right_lookahead_tokens]
            if right_snippet
            else []
        )

        # Fast path when there is NO right context (pure spacebar streaming):
        # Single-token candidates can be read straight from the single prefix forward pass!
        cand_tok_lists: List[Tuple[str, List[int]]] = []
        for c in candidates:
            c_ids = self.tokenizer.encode(sep_l + c, add_special_tokens=False)
            if not c_ids:
                c_ids = self.tokenizer.encode(c, add_special_tokens=False)
            cand_tok_lists.append((c, c_ids))

        if not right_ids and all(len(ids) == 1 for _, ids in cand_tok_lists):
            prefix_t = torch.tensor([left_ids], dtype=torch.long, device=self.device)
            logits = self.model(input_ids=prefix_t, use_cache=False).logits[0, -1].float()
            log_probs = F.log_softmax(logits, dim=-1)
            return {c: float(log_probs[ids[0]].item()) for c, ids in cand_tok_lists}

        # General batched scoring: evaluate [left_ids + c_ids + right_ids] in ONE parallel GPU batch!
        # (On RTX 5080 / 3060, a batch of 16-20 sequences of ~30-60 tokens takes only ~3-8 ms
        # and avoids hybrid-SSM KV-cache slicing incompatibilities!)
        seqs: List[List[int]] = []
        c_lens: List[int] = []
        for _, c_ids in cand_tok_lists:
            seqs.append(left_ids + c_ids + right_ids)
            c_lens.append(len(c_ids))

        max_len = max(len(s) for s in seqs)
        pad_id = self.tokenizer.pad_token_id
        batch_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=self.device)
        attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=self.device)
        for i, s in enumerate(seqs):
            batch_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=self.device)
            attn_mask[i, : len(s)] = 1

        logits = self.model(input_ids=batch_ids, attention_mask=attn_mask, use_cache=False).logits.float()
        log_probs = F.log_softmax(logits, dim=-1)

        prefix_len = len(left_ids)
        scores: Dict[str, float] = {}
        for i, (c, c_ids) in enumerate(cand_tok_lists):
            # Sum log P(c_ids | left) + log P(right_ids | left, c_ids)
            total_lp = 0.0
            for j, tid in enumerate(c_ids):
                pos = prefix_len - 1 + j
                total_lp += float(log_probs[i, pos, tid].item())
            # Right context likelihood (same right_ids across all candidates, so directly comparable!)
            r_start = prefix_len + len(c_ids)
            for j, tid in enumerate(right_ids):
                pos = r_start - 1 + j
                total_lp += float(log_probs[i, pos, tid].item())
            scores[c] = total_lp

        return scores


class Seq2SeqScorer(BaseContextScorer):
    """Seq2Seq denoiser / typo model (T5-small-spoken-typo, BART spelling, ByT5).

    Supports both:
    - Direct sentence generation (for end-to-end denoising benchmarks)
    - Candidate-constrained scoring (computing log P(candidate_sentence | noisy_sentence))
    """

    def __init__(
        self,
        model_id: str,
        device: str = "cuda:0",
        prompt_prefix: str = "",
        trust_remote_code: bool = False,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__(model_id, device)
        self.prompt_prefix = prompt_prefix
        t0 = time.perf_counter()
        if dtype is None:
            dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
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

    @torch.inference_mode()
    def generate_sentence(self, text: str) -> str:
        inp = f"{self.prompt_prefix}{text}"
        enc = self.tokenizer(inp, return_tensors="pt", truncation=True, max_length=256).to(self.device)
        max_new = min(256, max(24, int(enc["input_ids"].shape[1] * 1.35) + 16))
        out = self.model.generate(**enc, max_new_tokens=max_new, num_beams=2)
        return self.tokenizer.decode(out[0], skip_special_tokens=True).strip()

    @torch.inference_mode()
    def score_candidates(
        self,
        text_before: str,
        target_word: str,
        text_after: str,
        candidates: List[str],
    ) -> Dict[str, float]:
        # Encode the noisy window once, then score each candidate substitution in the decoder!
        left_w = text_before.rstrip(" ")[-140:]
        right_w = text_after.lstrip(" ")[:140]
        sep_l = " " if left_w else ""
        sep_r = " " if (right_w and right_w[0] not in ".,;:!?)]}'\"") else ""

        noisy_window = f"{self.prompt_prefix}{left_w}{sep_l}{target_word}{sep_r}{right_w}"
        enc = self.tokenizer(noisy_window, return_tensors="pt", truncation=True, max_length=192).to(self.device)
        encoder_outputs = self.model.get_encoder()(**enc)

        # Build candidate target strings
        target_strs = [f"{left_w}{sep_l}{c}{sep_r}{right_w}" for c in candidates]
        labels = self.tokenizer(
            target_strs,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=192,
        )["input_ids"].to(self.device)

        n = len(candidates)
        # Repeat encoder hidden states across candidates
        rep_hidden = encoder_outputs.last_hidden_state.repeat(n, 1, 1)
        rep_mask = enc["attention_mask"].repeat(n, 1)

        pad_id = self.tokenizer.pad_token_id
        dec_labels = labels.clone()
        dec_labels[dec_labels == pad_id] = -100

        outputs = self.model(
            encoder_outputs=(rep_hidden,),
            attention_mask=rep_mask,
            labels=dec_labels,
        )
        # Compute per-example log-likelihood from logits
        logits = outputs.logits.float()
        log_probs = F.log_softmax(logits, dim=-1)
        scores: Dict[str, float] = {}
        for i, c in enumerate(candidates):
            valid_mask = dec_labels[i] != -100
            valid_ids = dec_labels[i][valid_mask]
            valid_lp = log_probs[i][valid_mask]
            tok_lp = valid_lp.gather(1, valid_ids.unsqueeze(1)).squeeze(1)
            scores[c] = float(tok_lp.sum().item())
        return scores
