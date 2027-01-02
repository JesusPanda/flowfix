"""Unified FlowFix autocorrect engine: guards + candidate generator + neural context scorer."""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from os.path import commonprefix
from typing import Collection, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from engine.candidates import Candidate, CandidateGenerator
from engine.guards import is_in_protected_markdown_span, preserve_casing, should_protect_word, surface_form
from engine.scorers import BaseContextScorer, ScoreRequest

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
    # How much of its lead a long non-word gives up when it clearly points at one word (see `_points_at_one_word`).
    # The more slips, the less likely the scorers find the typo, but 5 slips in 17 letters still leave only one reading.
    long_word_allowance: float = 4.0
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
    # Merge adjacent tokens that were accidentally split by a stray space ("to gether" -> "together")
    enable_merge: bool = True
    merge_margin: float = 3.0
    # Recognize Italian text, keep the English model away from it, and fix clear Italian misspellings
    italian: bool = True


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


@dataclass
class _Pending:
    """A word that only the context scorer can decide on."""

    request: ScoreRequest
    keystroke_ms: Optional[List[float]]
    prepare_ms: float


class _AnyOf:
    """Membership in any of several sets, without copying them. A vault can have 20,000 terms."""

    def __init__(self, *sets: Collection[str]) -> None:
        self.sets = sets

    def __contains__(self, word: str) -> bool:
        return any(word in s for s in self.sets)


def _points_at_one_word(typed: str, ranked: Sequence[Tuple[Candidate, float]]) -> bool:
    """Whether a long non-word is a mangled spelling of the top candidate, rather than a rare word of its own.

    Tuned on human misspellings against valid but unlisted words from Wikipedia, for all three model sizes.
    """
    if len(typed) < 10 or not ranked:
        return False
    best, score = ranked[0]
    if " " in best.word or best.edit_dist > 0.35 * max(len(typed), len(best.word)):
        return False
    if len(ranked) > 1 and score - ranked[1][1] < 4.0:
        return False
    # Another ending on the same word ("cytogenetic", "cytogenetics") is usually a word too
    return len(commonprefix((typed, best.word))) < min(len(typed), len(best.word)) - 2


class FlowFixEngine:
    """Real-time single-word, trailing-window, and sentence-level autocorrector."""

    def __init__(
        self,
        scorer: Optional[BaseContextScorer] = None,
        config: Optional[EngineConfig] = None,
        candidates: Optional[CandidateGenerator] = None,
    ) -> None:
        self.scorer = scorer
        self.config = config or EngineConfig()
        # Independent of the model and slow to build, so a new engine can take over an existing one.
        self.candidates = candidates or CandidateGenerator(max_symspell_dist=2)
        self.italian = self.candidates.italian if self.config.italian else None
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

    def forget_words(self, words: Iterable[str]) -> None:
        """Take back earlier rejections of fixes for these words, so they can be fixed again."""
        lows = {w.strip().lower() for w in words}
        self.personal_allowlist = {w for w in self.personal_allowlist if w.lower() not in lows}
        self.rejected_pairs = {p for p in self.rejected_pairs if p[0] not in lows}

    def forget_everything(self) -> None:
        """Drop all that was learned from the user's edits. Vault terms and ignored words are settings, and stay."""
        self.personal_allowlist.clear()
        self.rejected_pairs.clear()
        self.candidates.personal_confusions.clear()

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
        step = self._prepare(text_before, target_word, text_after, mode, vault_terms, keystroke_ms)
        if isinstance(step, WordDecision):
            return step
        t0 = time.perf_counter()
        scores = self._score([step.request])[0]
        return self._decide(step, scores, t0)

    def correct_window(
        self,
        text_before: str,
        words: Sequence[str],
        gaps: Sequence[str],
        text_after: str = "",
        mode: str = "delayed",
        vault_terms: Optional[Iterable[str]] = None,
    ) -> List[WordDecision]:
        """Judge consecutive words, where `gaps[i]` is the text between word i and the next one.

        Non-words come first, then real words with those fixes already in their context. Within each round a word
        sees the fixes made to the words before it.
        """
        current = list(words)
        decisions: Dict[int, WordDecision] = {}

        def prepare(i: int) -> Union[WordDecision, _Pending]:
            before = text_before + "".join(current[j] + gaps[j] for j in range(i))
            after = gaps[i] + "".join(current[j] + gaps[j] for j in range(i + 1, len(current))) + text_after
            return self._prepare(before, words[i], after, mode, vault_terms, None)

        def settle(i: int, decision: WordDecision) -> bool:
            decisions[i] = decision
            if decision.action == "replace":
                current[i] = decision.replacement
            return current[i] != words[i]

        def judge(indices: List[int], together: bool) -> None:
            while indices:
                steps = [(i, prepare(i)) for i in (indices if together else indices[:1])]
                pending = [s for _, s in steps if isinstance(s, _Pending)]
                t0 = time.perf_counter()
                scores = iter(self._score([p.request for p in pending]) if pending else ())
                done = 0
                for i, step in steps:
                    done += 1
                    decision = step if isinstance(step, WordDecision) else self._decide(step, next(scores), t0)
                    # The words after a fix were judged in a context that no longer exists, so judge them again.
                    if settle(i, decision):
                        break
                indices = indices[done:]

        known = [self.candidates.is_known_word(w) for w in words]
        # Most non-words get fixed, which would make judging the later ones along with them wasted work.
        judge([i for i, k in enumerate(known) if not k], together=False)
        # Real words are rarely replaced, so one model pass usually settles all of them.
        judge([i for i, k in enumerate(known) if k], together=bool(self.scorer and self.scorer.supports_batching))
        return [decisions[i] for i in range(len(words))]

    def _score(self, requests: Sequence[ScoreRequest]) -> List[Dict[str, float]]:
        if self.scorer is None:
            return [{c.word: 0.0 for c in r.candidates} for r in requests]
        return self.scorer.score_requests(requests)

    def _prepare(
        self,
        text_before: str,
        target_word: str,
        text_after: str,
        mode: str,
        vault_terms: Optional[Iterable[str]],
        keystroke_ms: Optional[List[float]],
    ) -> Union[WordDecision, _Pending]:
        """Everything that needs no model. Settles the word if that is enough."""
        t0 = time.perf_counter()

        # Combine synced non-word vault terms + per-request extra vault terms (additive, never replacing!)
        extra_vault: Set[str] = set()
        if vault_terms:
            for raw in vault_terms:
                for part in re.split(r"[\s/_|:]+", (raw or "").strip()):
                    part = part.strip(".,;:!?\"'()[]{}")
                    if len(part) >= 2 and not self.candidates._in_dict(part.lower()):
                        extra_vault.add(part)

        protected, guard_reason = should_protect_word(
            target_word,
            text_before=text_before,
            text_after=text_after,
            known_dict=self.candidates.known_words,
            vault_terms=_AnyOf(self.candidates.vault_protected_non_words, extra_vault),
            personal_allowlist=_AnyOf(self.personal_allowlist, self.candidates.custom_protected),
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

        if self.italian is not None and self.italian.is_italian(text_before, target_word, text_after):
            return self._decide_italian(target_word, text_after, t0)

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

        request = ScoreRequest(text_before, target_word, text_after, cands, is_known)
        return _Pending(request, keystroke_ms, (time.perf_counter() - t0) * 1000.0)

    def _decide_italian(self, word: str, text_after: str, t0: float) -> WordDecision:
        """The model only knows English, so Italian words are settled by the dictionary alone."""
        known = self.italian.is_word(word) or self.candidates.is_known_word(word)
        fix = None if known else self.italian.best_fix(word, text_after)
        if fix is not None and (word.lower(), fix[0].lower()) in self.rejected_pairs:
            fix = None
        replacement, confidence, cands = fix or (word, 1.0, [])
        return WordDecision(
            action="replace" if fix else "keep",
            original=word,
            replacement=preserve_casing(word, replacement) if fix else word,
            confidence=round(confidence, 4),
            reason="non_word:italian" if fix else "protected:italian",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            is_known_word=known,
            candidates=[(w, round(s, 3)) for w, s in cands],
        )

    def _decide(self, pending: _Pending, ctx_scores: Dict[str, float], t0: float) -> WordDecision:
        """Turn context scores into a decision. `t0` is when scoring began."""
        target_word, cands, is_known = pending.request.target_word, pending.request.candidates, pending.request.is_known
        keystroke_ms = pending.keystroke_ms
        t_low = target_word.lower()
        is_joint = self.scorer is not None and self.scorer.is_joint_ranker

        def latency_ms() -> float:
            return pending.prepare_ms + (time.perf_counter() - t0) * 1000.0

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
        if not is_known and _points_at_one_word(t_low, [p for p in combined if not p[0].is_original]):
            orig_score -= self.config.long_word_allowance
            combined = [(c, orig_score if c.is_original else score) for c, score in combined]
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
            # Non-word replacement confidence: margin over unknown original + lead over #2 candidate
            conf = _sigmoid((margin + 0.65) * 0.85) * _sigmoid(top2_gap * 1.1 + 0.8)
        if best_cand.is_original:
            return WordDecision(
                action="keep",
                original=target_word,
                replacement=target_word,
                confidence=round(conf, 4),
                reason="original_top_ranked",
                latency_ms=latency_ms(),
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
                    latency_ms=latency_ms(),
                    is_known_word=is_known,
                    candidates=top_list,
                )

        if margin >= required_margin:
            rep = surface_form(target_word, best_cand.word)
            return WordDecision(
                action="replace",
                original=target_word,
                replacement=rep,
                confidence=round(conf, 4),
                reason=f"{'real_word' if is_known else 'non_word'}:{best_cand.source}",
                latency_ms=latency_ms(),
                is_known_word=is_known,
                candidates=top_list,
            )

        return WordDecision(
            action="keep",
            original=target_word,
            replacement=target_word,
            confidence=round(conf, 4),
            reason="below_margin",
            latency_ms=latency_ms(),
            is_known_word=is_known,
            candidates=top_list,
        )

    def correct_text(self, text: str) -> Tuple[str, List[Dict]]:
        """Correct a full sentence/paragraph using easy-first 2-pass decoding.

        Pass 0: Merge accidentally split words ("to gether" -> "together").
        Pass 1: Fix confident non-word typos left-to-right (cleaning dirty context!).
        Pass 2: Check real-word errors on the cleaned context (with full left+right context).
        """
        current = text
        applied: List[Dict] = []

        if self.config.enable_merge and self.scorer is not None and self.scorer.is_joint_ranker:
            current = self._merge_pass(current, applied)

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

    def _merge_pass(self, text: str, applied: List[Dict]) -> str:
        """Join adjacent tokens that were one word, before per-token passes can "fix" the halves apart."""
        pos = 0
        while True:
            matches = list(TOKEN_RE.finditer(text, pos))
            merged = False
            for m1, m2 in zip(matches, matches[1:]):
                if text[m1.end() : m2.start()] != " ":
                    continue
                dec = self.merge_pair(text[: m1.start()], m1.group(0), m2.group(0), text[m2.end() :])
                if dec is None or dec.action != "replace":
                    continue
                applied.append(
                    {
                        "original": dec.original,
                        "replacement": dec.replacement,
                        "reason": dec.reason,
                        "confidence": dec.confidence,
                        "latency_ms": dec.latency_ms,
                    }
                )
                text = text[: m1.start()] + dec.replacement + text[m2.end() :]
                pos = m1.start() + len(dec.replacement)
                merged = True
                break
            if not merged:
                return text

    def merge_pair(self, text_before: str, a: str, b: str, text_after: str) -> Optional[WordDecision]:
        """Decide whether typed "a b" should be one word. None when it is not even a plausible merge."""
        t0 = time.perf_counter()
        phrase = f"{a} {b}"
        found = self.candidates.merge_candidates(a, b)
        if found is None:
            return None
        both_known, cands = found
        p_low = phrase.lower()
        cands = [
            c for c in cands
            if c.source != "merge" or (p_low, c.word.lower()) not in self.rejected_pairs
        ]
        if not any(c.source == "merge" for c in cands):
            return None
        if self.italian is not None and self.italian.is_italian(text_before, phrase, text_after):
            return None
        gen = self.candidates
        allowlist = _AnyOf(self.personal_allowlist, gen.custom_protected)
        for word, before, after in ((a, text_before, f" {b}{text_after}"), (b, f"{text_before}{a} ", text_after)):
            if len(word) == 1 and word in "aAiI":
                # A stray one-letter half ("a bout", "I nside") is what a merge repairs,
                # so exempt ONLY single_char while keeping markdown/syntax/allowlist guards.
                if is_in_protected_markdown_span(before, after):
                    return None
                if before and before[-1] in "#@/\\~_.":
                    return None
                if word in allowlist or word.lower() in allowlist:
                    return None
                continue
            if should_protect_word(
                word,
                text_before=before,
                text_after=after,
                known_dict=gen.known_words,
                vault_terms=gen.vault_protected_non_words,
                personal_allowlist=allowlist,
                protect_proper_names=self.config.protect_proper_names,
            )[0]:
                return None
        scores = self._score([ScoreRequest(text_before, phrase, text_after, cands, both_known)])[0]
        ranked = sorted(cands, key=lambda c: scores[c.word], reverse=True)
        best, margin = ranked[0], scores[ranked[0].word] - scores[cands[0].word]
        need = self.config.merge_margin if both_known else self.config.non_word_margin
        replace = best.source == "merge" and margin >= need
        return WordDecision(
            action="replace" if replace else "keep",
            original=phrase,
            replacement=preserve_casing(a, best.word) if replace else phrase,
            confidence=round(1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, margin - need + 2.0)))), 4),
            reason="split_merge:merge" if replace else "below_margin",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            is_known_word=both_known,
            candidates=[(c.word, round(scores[c.word], 3)) for c in ranked[:5]],
        )
