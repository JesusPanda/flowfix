"""GPU-accelerated Masked LM context scorer and device memory helpers."""

from __future__ import annotations

import gc
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForMaskedLM, AutoTokenizer

from engine.candidates import Candidate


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


# Metal compiles the model anew for every tensor shape it has not seen and keeps the result for good, so text of ever
# changing length would use more and more memory. Rounding sizes up leaves only a handful of shapes.
SEQ_BUCKETS: Tuple[int, ...] = (32, 64, 128, 256)
CANDIDATE_BUCKET = 16


def needs_fixed_shapes(device: str) -> bool:
    return device.startswith("mps")


def round_up_length(n: int) -> int:
    return next((size for size in SEQ_BUCKETS if n <= size), n)


def round_up_count(n: int) -> int:
    """To a power of two."""
    return 1 << max(0, n - 1).bit_length()


def round_up_candidates(n: int) -> int:
    return -(-n // CANDIDATE_BUCKET) * CANDIDATE_BUCKET


@dataclass
class ScoreRequest:
    """One word to judge in its context."""

    text_before: str
    target_word: str
    text_after: str
    candidates: List[Candidate]
    is_known: bool


class BaseContextScorer(ABC):
    """Unified interface: returns log-likelihood / compatibility score per candidate word.

    A new kind of model only has to implement `score_candidates`. Overriding `score_requests` and setting
    `supports_batching` lets the engine judge several words in one model pass.
    """

    # The scores already include the typo model and the prior for keeping the word
    is_joint_ranker = False
    # `score_requests` is cheaper than scoring the same requests one by one
    supports_batching = False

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

    def score_requests(self, requests: Sequence[ScoreRequest]) -> List[Dict[str, float]]:
        """Score several words, each on its own terms. The result is in the order of `requests`."""
        return [
            self.score_candidates(r.text_before, r.target_word, r.text_after, [c.word for c in r.candidates])
            for r in requests
        ]

    def warmup(self) -> None:
        # GPU kernels are loaded the first time a shape needs them, which can take over 100 ms. Better now than while
        # someone types, so cover contexts from empty to full, and candidates of one and of several tokens.
        before, after = "I want to fix every misspelled ", "in this sentence quickly. "
        for left, right in (("", ""), ("I want ", ""), ("", after), (before, after), (before * 5, after), (before * 14, after * 5)):
            for candidates in (["world", "word"], ["world", "word", "work", "don't", "every time", "compromising"]):
                self.score_candidates(left, "world", right, candidates)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize(self.device)
        elif self.device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()
            torch.mps.empty_cache()  # Left over from loading and compiling

    def unload(self) -> None:
        for attr in ("runner", "model", "tokenizer"):
            if hasattr(self, attr):
                delattr(self, attr)
        free_gpu_memory(self.device)


@dataclass
class _Slot:
    """Where a candidate's tokens are read from: masked position `first + i` predicts `token_ids[i]`."""

    first: int
    token_ids: List[int]
    weight: float = 1.0
    bias: float = 0.0


@dataclass
class ContextScores:
    """What a masked LM says about a batch of requests. K is the largest number of candidates."""

    # log-prob per candidate, 0 where a request has fewer than K
    candidate_logp: torch.Tensor  # (R, K)
    # hidden state at the single mask that stands for the word
    mask_hidden: torch.Tensor  # (R, H)
    # False if the context was so long that the mask itself got cut off
    has_mask: List[bool]


class MaskedLMRunner:
    """Runs any HuggingFace `*ForMaskedLM` over a batch of words in a single forward pass.

    Knows nothing about the architecture. It relies on `base_model` returning `last_hidden_state`, which is the
    contract of every such class, to compute vocabulary logits at the masked positions only.
    """

    MAX_TOKENS = 256
    MAX_SIDE_TOKENS = 110
    MAX_WORD_TOKENS = 4
    WORD_CACHE_SIZE = 10_000

    def __init__(self, model: torch.nn.Module, tokenizer, device: str, max_context_chars: int) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_context_chars = max_context_chars
        self.fixed_shapes = needs_fixed_shapes(device)
        self.mask_token = tokenizer.mask_token or "<mask>"
        self.mask_token_id = tokenizer.mask_token_id
        self.pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

        def special(*ids: Optional[int]) -> List[int]:
            return next(([i] for i in ids if i is not None), [])

        self._bos = special(tokenizer.cls_token_id, tokenizer.bos_token_id)
        self._eos = special(tokenizer.sep_token_id, tokenizer.eos_token_id)

        # The Rust tokenizer without its Python wrapper, which costs several times the actual work.
        self._backend = getattr(tokenizer, "backend_tokenizer", None)
        if self._backend is not None:
            # tokenizer.json can carry the truncation and padding used in training.
            self._backend.no_truncation()
            self._backend.no_padding()
        sample_sp, sample_ns = self._encode(" the"), self._encode("the")
        self.uses_space_prefix = (sample_sp != sample_ns) and len(sample_sp) == 1
        self._word_cache: Dict[str, List[int]] = {}

        # (row, column) of the positions the current pass is about, and their hidden states once it is done
        self._positions: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._hidden: Optional[torch.Tensor] = None
        self._hook = model.base_model.register_forward_hook(self._keep_positions)

    def close(self) -> None:
        self._hook.remove()

    def _keep_positions(self, _module, _inputs, output):
        """Drop every other position before the vocabulary head, which is by far the widest layer, sees them."""
        if self._positions is not None:
            self._hidden = output.last_hidden_state[self._positions]
            output.last_hidden_state = self._hidden.unsqueeze(1)
        return output

    def _encode(self, text: str) -> List[int]:
        if self._backend is not None:
            return self._backend.encode(text, add_special_tokens=False).ids
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _encode_word(self, word: str, need_space: bool) -> List[int]:
        key = f" {word}" if need_space else word
        ids = self._word_cache.get(key)
        if ids is None:
            if len(self._word_cache) >= self.WORD_CACHE_SIZE:
                self._word_cache.clear()
            ids = self._word_cache[key] = self._encode(key) or self._encode(word)
        return ids

    def _forward(self, sequences: List[List[int]], positions: List[Tuple[int, int]]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return hidden states (P, H) and log-probs (P, V) at `positions`, given as (sequence, offset)."""
        width = max(map(len, sequences))
        if self.fixed_shapes:
            # The fillers repeat real rows and positions, and nobody reads their results.
            width = round_up_length(width)
            sequences = sequences + sequences[:1] * (round_up_count(len(sequences)) - len(sequences))
            positions = positions + positions[:1] * (round_up_count(len(positions)) - len(positions))
        input_ids = torch.tensor(
            [seq + [self.pad_token_id] * (width - len(seq)) for seq in sequences], dtype=torch.long
        )
        attention_mask = torch.tensor([[1] * len(seq) + [0] * (width - len(seq)) for seq in sequences], dtype=torch.long)
        rows, columns = torch.tensor(positions, dtype=torch.long, device=self.device).unbind(1)
        self._positions = (rows, columns)
        try:
            logits = self.model(
                input_ids=input_ids.to(self.device), attention_mask=attention_mask.to(self.device)
            ).logits
            hidden = self._hidden
        finally:
            self._positions = self._hidden = None
        return hidden, F.log_softmax(logits[:, 0].float(), dim=-1)

    def score(self, requests: Sequence[ScoreRequest], long_word_logp: Optional[float] = None,
              unknown_original_logp: Optional[float] = None) -> ContextScores:
        """Log-prob of every candidate in its context.

        - Single-token candidates are read off one mask.
        - Candidates of 2-4 tokens ("don't", "every time", "compromising") get as many masks as they have tokens, so
          they are never penalized for being split into subwords.
        - Longer ones get `long_word_logp`, or an estimate from their first token if that is None.
        - `unknown_original_logp`, if given, is the score of a typed non-word, so that an accidental subword prefix
          (e.g. "com" in "comprosoming") never beats a genuine word.
        """
        sequences: List[List[int]] = []
        positions: List[Tuple[int, int]] = []
        has_mask: List[bool] = []
        slots: List[List[_Slot]] = []
        mask_rows: List[int] = []

        def add(sequence: List[int], start: int, count: int) -> int:
            first = len(positions)
            positions.extend((len(sequences), start + i) for i in range(count))
            sequences.append(sequence)
            return first

        limit = self.MAX_TOKENS - len(self._bos) - len(self._eos)
        for r in requests:
            left = r.text_before[-self.max_context_chars :].rstrip(" ")
            right = r.text_after[: self.max_context_chars].lstrip(" ")
            spaced = bool(left) and not left.endswith(("\n", "(", "[", '"', "'"))
            need_space = self.uses_space_prefix and spaced
            sep_l = " " if spaced else ""
            sep_r = " " if (right and right[0] not in ".,;:!?)]}'\"") else ""

            sequence = self._bos + self._encode(f"{left}{sep_l}{self.mask_token}{sep_r}{right}")[:limit] + self._eos
            found = self.mask_token_id in sequence
            has_mask.append(found)
            single = add(sequence, sequence.index(self.mask_token_id) if found else 0, 1)
            mask_rows.append(single)

            sides: Optional[Tuple[List[int], List[int]]] = None
            by_length: Dict[int, int] = {}
            row: List[_Slot] = []
            for c in r.candidates:
                if c.is_original and not r.is_known and unknown_original_logp is not None:
                    row.append(_Slot(0, [], bias=unknown_original_logp))
                    continue
                ids = self._encode_word(c.word, need_space)
                n = len(ids)
                if n == 1:
                    row.append(_Slot(single, ids))
                elif 2 <= n <= self.MAX_WORD_TOKENS:
                    if n not in by_length:
                        if sides is None:
                            sides = (
                                self._encode(left)[-self.MAX_SIDE_TOKENS :],
                                self._encode(sep_r + right)[: self.MAX_SIDE_TOKENS] if right else [],
                            )
                        before = self._bos + sides[0]
                        by_length[n] = add(before + [self.mask_token_id] * n + sides[1] + self._eos, len(before), n)
                    row.append(_Slot(by_length[n], ids, weight=1.0 / n**0.65))
                elif long_word_logp is not None:
                    row.append(_Slot(0, [], bias=long_word_logp))
                else:
                    row.append(_Slot(single, ids[:1], bias=-0.6 * (n - 1)))
            slots.append(row)

        hidden, logp = self._forward(sequences, positions)

        # One lookup for all candidates, so the GPU is not asked for one number at a time.
        width = max(map(len, slots))
        empty = _Slot(0, [])
        if self.fixed_shapes:
            width = round_up_candidates(width)
            fillers = round_up_count(len(slots)) - len(slots)
            slots += [[empty]] * fillers
            mask_rows += [0] * fillers
        vocab = logp.size(-1)
        index: List[int] = []
        weight: List[float] = []
        bias: List[float] = []
        for row in slots:
            for slot in row + [empty] * (width - len(row)):
                gap = self.MAX_WORD_TOKENS - len(slot.token_ids)
                index += [(slot.first + i) * vocab + t for i, t in enumerate(slot.token_ids)] + [0] * gap
                weight += [slot.weight] * len(slot.token_ids) + [0.0] * gap
                bias.append(slot.bias)
        shape = (len(slots), width, self.MAX_WORD_TOKENS)
        picked = logp.view(-1)[torch.tensor(index, device=self.device)] * torch.tensor(weight, device=self.device)
        candidate_logp = picked.view(shape).sum(-1) + torch.tensor(bias, device=self.device).view(shape[:2])
        return ContextScores(candidate_logp, hidden[torch.tensor(mask_rows, device=self.device)], has_mask)


class MLMScorer(BaseContextScorer):
    """Off-the-shelf bidirectional MLM scorer for any HuggingFace masked LM (Ettin / RoBERTa / ...).

    Used as the fallback when no fine-tuned Two-Tower checkpoint is present locally.
    """

    supports_batching = True

    def __init__(
        self,
        model_id: str,
        device: str = "cuda:0",
        trust_remote_code: bool = False,
        dtype: Optional[torch.dtype] = None,
        max_context_chars: int = 420,
    ) -> None:
        super().__init__(model_id, device)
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
        self.runner = MaskedLMRunner(self.model, self.tokenizer, device, max_context_chars)

    @torch.inference_mode()
    def score_requests(self, requests: Sequence[ScoreRequest]) -> List[Dict[str, float]]:
        scores = self.runner.score(requests, long_word_logp=-14.0)
        return [
            dict(zip((c.word for c in r.candidates), row if found else [-15.0] * len(row)))
            for r, row, found in zip(requests, scores.candidate_logp.tolist(), scores.has_mask)
        ]

    def score_candidates(
        self,
        text_before: str,
        target_word: str,
        text_after: str,
        candidates: List[str],
    ) -> Dict[str, float]:
        plain = [Candidate(w, 0.0, 0.0, 0.0, False, False, "plain") for w in candidates]
        return self.score_requests([ScoreRequest(text_before, target_word, text_after, plain, True)])[0]
