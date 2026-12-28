"""Unified FlowFix autocorrect engine: guards + candidate generator + neural context scorer."""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

from engine.candidates import Candidate, CandidateGenerator
from engine.guards import preserve_casing, should_protect_word
from engine.scorers import BaseContextScorer, Seq2SeqScorer

# Matches word-like spans (including Unicode accented letters like Björn/Chloé) along with offsets
TOKEN_RE = re.compile(r"[A-Za-z\u00C0-\u024F0-9]+(?:['\u2019-][A-Za-z\u00C0-\u024F0-9]+)*")


@dataclass
class EngineConfig:
    # Weight on noisy-channel score log P_typo(typed | candidate)
    channel_weight: float = 1.0
    # Weight on neural context log-probability
    context_weight: float = 1.0
    # Small tie-breaker weight on dictionary word frequency
    freq_weight: float = 0.12
    # Minimum score margin over keeping original for NON-WORDS (relatively permissive)
    non_word_margin: float = 0.25
    # Minimum score margin over keeping original for REAL WORDS (strict to avoid false fixes!)
    # Note: candidates already pay ~2.0-2.5 channel edit penalty, so margin 3.2 means >= ~5.3 log-prob (~200x) context win!
    real_word_margin: float = 3.2
    # Extra margin required to replace a capitalized real word
    cap_real_word_extra_margin: float = 2.0
    # Max weighted edit distance allowed for a REAL-WORD replacement
    max_real_word_edit_dist: float = 1.45
    # Max candidates passed to the neural scorer
    max_candidates: int = 16
    # Whether to protect capitalized proper names
    protect_proper_names: bool = True
    # Whether to attempt real-word context fixes
    enable_real_word_fixes: bool = True
    # Easy-first 2-pass sentence correction (Pass 1: non-words, Pass 2: real-words on clean ctx)
    two_pass_sentence: bool = True


@dataclass
class WordDecision:
    action: str  # "keep" | "replace"
    original: str
    replacement: str
    confidence: float
    reason: str
    latency_ms: float
    is_known_word: bool
    candidates: List[Tuple[str, float]] = field(default_factory=list)


class FlowFixEngine:
    """Real-time single-word, trailing-window, and sentence-level autocorrector."""

    def __init__(
        self,
        scorer: Optional[BaseContextScorer] = None,
        config: Optional[EngineConfig] = None,
    ) -> None:
        self.scorer = scorer
        self.config = config or EngineConfig()
        self.candidates = CandidateGenerator(max_symspell_dist=2)
        self.personal_allowlist: Set[str] = set()
        self.rejected_pairs: Set[Tuple[str, str]] = set()

    def set_vault_terms(
        self,
        terms: Iterable[str],
        custom_terms: Optional[Iterable[str]] = None,
    ) -> int:
        return self.candidates.set_vault_terms(terms, protect_non_words=True, custom_always_protect=custom_terms)

    def add_allowlist_word(self, word: str) -> None:
        w = word.strip()
        if w:
            self.personal_allowlist.add(w)
            self.personal_allowlist.add(w.lower())

    def record_rejection(self, typed: str, suggested: str, error_type: Optional[str] = None) -> None:
        t = typed.strip().lower()
        s = suggested.strip().lower()
        if t and s:
            self.rejected_pairs.add((t, s))
            # Per protocol v1: ONLY allowlist non-words; never allowlist a dictionary word
            # (otherwise undoing 'world' -> 'word' once would permanently disable it!).
            is_non_word = (
                error_type == "non_word"
                if error_type is not None
                else (not self.candidates.is_known_word(typed))
            )
            if is_non_word:
                self.add_allowlist_word(typed)

    def record_backspace_correction(
        self,
        typed_before: str,
        typed_after: str,
        typed_before_complete: bool = True,
    ) -> None:
        weight = 1.0 if typed_before_complete else 0.45
        self.candidates.record_personal_correction(typed_before, typed_after, weight=weight)

    def correct_word(
        self,
        text_before: str,
        target_word: str,
        text_after: str = "",
        mode: str = "space",
        vault_terms: Optional[Iterable[str]] = None,
        keystroke_ms: Optional[List[float]] = None,
    ) -> WordDecision:
        """Decide whether to keep or replace `target_word` given surrounding context."""
        t0 = time.perf_counter()

        # Combine synced non-word vault terms + per-request extra vault terms (additive, never replacing!)
        protected_vault: Set[str] = set(self.candidates.vault_protected_non_words)
        if vault_terms:
            for raw in vault_terms:
                for part in re.split(r"[\s/_|:]+", (raw or "").strip()):
                    part = part.strip(".,;:!?\"'()[]{}")
                    if len(part) >= 2 and not self.candidates._in_dict(part.lower()):
                        protected_vault.add(part)
        combined_allowlist = self.personal_allowlist | self.candidates.custom_protected

        protected, guard_reason = should_protect_word(
            target_word,
            text_before=text_before,
            text_after=text_after,
            known_dict=self.candidates.known_words,
            vault_terms=protected_vault,
            personal_allowlist=combined_allowlist,
            protect_proper_names=self.config.protect_proper_names,
        )
        if protected:
            return WordDecision(
                action="keep",
                original=target_word,
                replacement=target_word,
                confidence=1.0,
                reason=f"protected:{guard_reason}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                is_known_word=True,
            )

        # In pure spacebar mode (no right context), be extra cautious with real words unless enabled
        allow_real = self.config.enable_real_word_fixes and (
            mode != "space" or len(text_after.strip()) > 0
        )

        is_known, cands = self.candidates.generate(
            target_word,
            max_candidates=self.config.max_candidates,
            include_real_word_neighbors=allow_real,
        )

        # If known word and real-word fixing isn't active or no close neighbors exist, keep immediately (<0.2ms!)
        if is_known and (not allow_real or len(cands) <= 1):
            return WordDecision(
                action="keep",
                original=target_word,
                replacement=target_word,
                confidence=1.0,
                reason="known_word_fast_keep",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                is_known_word=True,
            )

        # Filter out previously rejected (typed, suggested) pairs
        t_low = target_word.lower()
        cands = [
            c for c in cands
            if c.is_original or (t_low, c.word.lower()) not in self.rejected_pairs
        ]

        # For real words, strictly filter candidates to close edits / confusion sets / phonetic matches
        if is_known:
            filtered: List[Candidate] = []
            for c in cands:
                if c.is_original:
                    filtered.append(c)
                elif (
                    c.source in ("confusion", "personal", "apostrophe")
                    or c.edit_dist <= self.config.max_real_word_edit_dist
                    or (c.phonetic_match and c.edit_dist <= 2.2)
                ):
                    filtered.append(c)
            cands = filtered
            if len(cands) <= 1:
                return WordDecision(
                    action="keep",
                    original=target_word,
                    replacement=target_word,
                    confidence=1.0,
                    reason="no_close_real_word_alt",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    is_known_word=True,
                )

        # Score candidates with the neural context scorer (or frequency-only baseline if scorer is None)
        cand_words = [c.word for c in cands]
        is_joint = bool(getattr(self.scorer, "is_joint_ranker", False))
        if self.scorer is not None and is_joint:
            ctx_scores = self.scorer.score_rich_candidates(
                text_before=text_before,
                target_word=target_word,
                text_after=text_after,
                candidates=cands,
                is_known=is_known,
            )
        elif self.scorer is not None:
            ctx_scores = self.scorer.score_candidates(
                text_before=text_before,
                target_word=target_word,
                text_after=text_after,
                candidates=cand_words,
            )
        else:
            ctx_scores = {c.word: 0.0 for c in cands}

        # Optional keystroke-timing feature: very slow typing (>280ms avg per char) boosts keep prior
        timing_keep_bonus = 0.0
        if keystroke_ms and len(keystroke_ms) >= 2:
            avg_gap = sum(keystroke_ms) / len(keystroke_ms)
            if avg_gap > 280.0:
                timing_keep_bonus = 1.2

        # Combine scores: context + noisy-channel + small frequency tiebreaker
        combined: List[Tuple[Candidate, float]] = []
        orig_score = -1e9
        for c in cands:
            ctx_s = ctx_scores.get(c.word, -15.0)
            if is_joint:
                total = ctx_s
            else:
                total = (
                    self.config.context_weight * ctx_s
                    + self.config.channel_weight * c.channel_logp
                    + self.config.freq_weight * c.freq_logp
                )
            if c.is_original:
                total += timing_keep_bonus
                orig_score = total
            combined.append((c, total))

        combined.sort(key=lambda pair: pair[1], reverse=True)
        best_cand, best_score = combined[0]
        top_list = [(c.word, round(sc, 3)) for c, sc in combined[:5]]

        # Compute calibrated action confidence in [0, 1] combining:
        # 1) P(best vs original) via sigmoid on (best_score - orig_score)
        # 2) Top-2 margin certainty so clear winners aren't diluted by 15 irrelevant candidates
        margin = best_score - orig_score
        second_score = combined[1][1] if len(combined) > 1 else (best_score - 6.0)
        top2_gap = best_score - second_score

        def _sigmoid(x: float) -> float:
            x = max(-25.0, min(25.0, x))
            return 1.0 / (1.0 + math.exp(-x))

        if best_cand.is_original:
            conf = _sigmoid(max(0.0, top2_gap) + 1.0)
        elif is_known:
            # Real-word replacement confidence: centered so margin >= real_word_margin maps >= 0.91
            conf = _sigmoid((margin - (self.config.real_word_margin - 2.1)) * 1.15)
            conf = min(conf, _sigmoid(top2_gap + 1.0))
        else:
            # Non-word replacement confidence: strong margin over original + top-2 lead
            conf = _sigmoid((margin - 0.1) * 0.75) * _sigmoid(top2_gap * 1.1 + 0.8)
        if best_cand.is_original:
            return WordDecision(
                action="keep",
                original=target_word,
                replacement=target_word,
                confidence=round(conf, 4),
                reason="original_top_ranked",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                is_known_word=is_known,
                candidates=top_list,
            )

        required_margin = self.config.real_word_margin if is_known else self.config.non_word_margin
        if is_known and target_word[0].isupper():
            required_margin += self.config.cap_real_word_extra_margin

        # Extra safety for real words: the context model itself MUST strongly prefer the alternative!
        if is_known and self.scorer is not None and not is_joint:
            orig_ctx = ctx_scores.get(t_low, -15.0)
            best_ctx = ctx_scores.get(best_cand.word, -15.0)
            if (best_ctx - orig_ctx) < 3.2:
                return WordDecision(
                    action="keep",
                    original=target_word,
                    replacement=target_word,
                    confidence=round(conf, 4),
                    reason="real_word_context_gap_too_small",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    is_known_word=is_known,
                    candidates=top_list,
                )

        if margin >= required_margin:
            # Preserve casing unless it's a pronoun contraction like "I'm"
            rep = best_cand.word
            if rep.lower() in {"i'm", "i've", "i'd", "i'll"}:
                rep = "I" + rep[1:]
            else:
                rep = preserve_casing(target_word, rep)

            return WordDecision(
                action="replace",
                original=target_word,
                replacement=rep,
                confidence=round(conf, 4),
                reason=f"{'real_word' if is_known else 'non_word'}:{best_cand.source}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                is_known_word=is_known,
                candidates=top_list,
            )

        return WordDecision(
            action="keep",
            original=target_word,
            replacement=target_word,
            confidence=round(conf, 4),
            reason="below_margin",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            is_known_word=is_known,
            candidates=top_list,
        )

    def correct_text(self, text: str) -> Tuple[str, List[Dict]]:
        """Correct a full sentence/paragraph using easy-first 2-pass decoding.

        Pass 1: Fix confident non-word typos left-to-right (cleaning dirty context!).
        Pass 2: Check real-word errors on the cleaned context (with full left+right context).
        """
        current = text
        applied: List[Dict] = []

        # Pass 1: Non-words first (so dirty neighbor words don't confuse real-word scoring)
        passes = [False, True] if (self.config.two_pass_sentence and self.config.enable_real_word_fixes) else [self.config.enable_real_word_fixes]

        for allow_real in passes:
            idx = 0
            while True:
                matches = list(TOKEN_RE.finditer(current))
                if idx >= len(matches):
                    break
                m = matches[idx]
                word = m.group(0)
                before = current[: m.start()]
                after = current[m.end() :]

                is_known = self.candidates.is_known_word(word)
                # In Pass 1, skip known words; in Pass 2, only check known words (non-words already handled)
                if self.config.two_pass_sentence and self.config.enable_real_word_fixes:
                    if not allow_real and is_known:
                        idx += 1
                        continue
                    if allow_real and not is_known:
                        idx += 1
                        continue

                dec = self.correct_word(
                    text_before=before,
                    target_word=word,
                    text_after=after,
                    mode="delayed" if allow_real else "space",
                )
                if dec.action == "replace" and dec.replacement != word:
                    current = before + dec.replacement + after
                    applied.append(
                        {
                            "original": word,
                            "replacement": dec.replacement,
                            "reason": dec.reason,
                            "confidence": dec.confidence,
                            "latency_ms": dec.latency_ms,
                        }
                    )
                    # If replacement split into 2 words, advance past both
                    idx += len(TOKEN_RE.findall(dec.replacement))
                else:
                    idx += 1

        return current, applied
