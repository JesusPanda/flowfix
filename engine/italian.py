"""Italian support: which language is being typed, and dictionary-only fixes for Italian words.

The neural ranker only knows English, so Italian text must never reach it. Every request carries the text around the
word, so the language is worked out from that each time and there is no state to keep in sync with the document.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from symspellpy import SymSpell, Verbosity

from engine.guards import COMMON_FIRST_NAMES

_DICTIONARY = Path(__file__).with_name("italian_words.txt")
_WORD_RE = re.compile(r"[^\W\d_]+(?:['\u2019-][^\W\d_]+)*")

# What can stand before an apostrophe: "l'ho", "dell'acqua", "c'era", "quest'anno"
_ELISIONS = frozenset(
    "l un d c s m t v n dell all nell sull dall coll quest quell com dov cos anch senz tutt mezz bell buon sant "
    "grand quant quattr nient neanch nessun qualcun ciascun gl pover degl agl negl sugl dagl po mo".split()
)
# Common chat spellings, which are neither typos nor in the dictionary. Shorter ones are never fixed anyway.
_SLANG = frozenset("qlcs xché perke vabbè vabbe raga rega regà tvtb ciaoo".split())

# Text is assumed English until it looks Italian.
_PRIOR = math.log(0.15 / 0.85)
# Chance of the language changing between two words. Low within a sentence, so a stray foreign word changes nothing.
_SWITCH_WORD, _SWITCH_SENTENCE, _SWITCH_LINE = 0.01, 0.05, 0.12
_SENTENCE_BREAK = re.compile(r"[.!?\u2026][\"'\u201d\u2019)\]]*\s")
# Smoothed probability of a word its language's dictionary lacks, and the most one word can say either way.
_UNSEEN = 2e-7
_MAX_EVIDENCE = 4.5
_CONTEXT_CHARS = 400


def strip_accents(word: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFD", word) if not unicodedata.combining(ch))


def _fold(word: str) -> str:
    return unicodedata.normalize("NFC", word).lower().replace("\u2019", "'")


class Italian:
    """Knows Italian words, recognizes Italian text, and fixes clear Italian misspellings."""

    MIN_FIX_LEN = 4
    # How sure a fix must be. There is no context model to catch a mistake, and a capital may start a name.
    MIN_CONFIDENCE, MIN_CONFIDENCE_CAPITALIZED = 0.7, 0.95
    # Context log-odds above which a word that is only Italian is left alone, whatever it could be a typo of.
    # Reached at the start of a text or line, but not within an English sentence.
    UNCLEAR_CONTEXT = -2.1
    # The most the word itself can say for Italian, by length
    EVIDENCE_PER_LETTER = 1.5
    _CACHE_SIZE = 4096

    def __init__(
        self,
        english_freq: Dict[str, int],
        is_english: Callable[[str], bool],
        distance: Callable[[str, str], float],
    ) -> None:
        self.freq: Dict[str, int] = {}
        for line in _DICTIONARY.read_text(encoding="utf-8").splitlines():
            word, count = line.split()
            self.freq[word] = int(count)
        self._total = float(sum(self.freq.values()))
        # One edit is as far as it is safe to go without a context model, and keeps the index small.
        self._symspell = SymSpell(max_dictionary_edit_distance=1, prefix_length=7)
        self._unaccented: Dict[str, str] = {}
        for word, count in self.freq.items():
            self._symspell.create_dictionary_entry(word, count)
            plain = strip_accents(word)
            if plain != word and plain not in self.freq:
                self._unaccented.setdefault(plain, word)  # The file is sorted by frequency
        self._english_freq = english_freq
        self._english_total = float(sum(english_freq.values())) or 1.0
        self._is_english = is_english
        self._distance = distance
        self._evidence_cache: "OrderedDict[str, float]" = OrderedDict()

    # ------------------------------------------------------------------
    # Words
    # ------------------------------------------------------------------
    @staticmethod
    def _split_elision(low: str) -> Tuple[str, str]:
        head, apostrophe, rest = low.partition("'")
        return (head + apostrophe, rest) if apostrophe and rest and head in _ELISIONS else ("", low)

    def is_word(self, word: str) -> bool:
        low = _fold(word)
        if low in self.freq or low in _SLANG:
            return True
        prefix, rest = self._split_elision(low)
        if prefix:
            return rest in self.freq
        return "-" in low and all(part in self.freq for part in low.split("-"))

    # ------------------------------------------------------------------
    # Language
    # ------------------------------------------------------------------
    def _evidence(self, low: str) -> float:
        """log P(word | Italian) - log P(word | English), limited so that no single word decides."""
        cached = self._evidence_cache.get(low)
        if cached is not None:
            return cached
        prefix, rest = self._split_elision(low)
        italian = self.freq.get(low) or (self.freq.get(rest, 0) if prefix else 0)
        english = self._english_freq.get(low, 0) if self._is_english(low) else 0
        if not italian and not english:
            value = 0.0
        else:
            value = math.log(italian / self._total + _UNSEEN) - math.log(english / self._english_total + _UNSEEN)
            value = max(-_MAX_EVIDENCE, min(_MAX_EVIDENCE, value))
        self._evidence_cache[low] = value
        if len(self._evidence_cache) > self._CACHE_SIZE:
            self._evidence_cache.popitem(last=False)
        return value

    @staticmethod
    def _switch(odds: float, gap: str) -> float:
        """Carry log-odds across a gap in which the writer may have changed language."""
        s = _SWITCH_LINE if "\n" in gap else _SWITCH_SENTENCE if _SENTENCE_BREAK.search(gap) else _SWITCH_WORD
        p = 1.0 / (1.0 + math.exp(-odds))
        p = p * (1.0 - s) + (1.0 - p) * s
        return math.log(p / (1.0 - p))

    def _read(self, text: str, matches: List["re.Match[str]"], start: float, forward: bool) -> float:
        odds, edge = start, None
        for m in matches:
            if edge is not None:
                odds = self._switch(odds, text[edge : m.start()] if forward else text[m.end() : edge])
            word = m.group(0)
            weight = 1.0
            if word[0].isupper() and word != "I":
                gap = text[: m.start()].rstrip(" \"'(")
                # A capital inside a sentence is probably a name, which says little about the language
                if gap and gap[-1] not in ".!?:\n":
                    weight = 0.3
                if word.lower() in COMMON_FIRST_NAMES:
                    weight = 0.0
            odds += weight * self._evidence(_fold(word))
            edge = m.end() if forward else m.start()
        if edge is not None:
            odds = self._switch(odds, text[edge:] if forward else text[:edge])
        return odds

    def context_odds(self, text_before: str, text_after: str = "") -> float:
        """Log-odds that the text around a word is Italian rather than English."""
        before = text_before[-_CONTEXT_CHARS:]
        odds = self._read(before, list(_WORD_RE.finditer(before)), _PRIOR, forward=True)
        after = text_after[:_CONTEXT_CHARS]
        # A window can end inside a word, and half a word is not evidence
        ahead = [m for m in _WORD_RE.finditer(after) if m.end() < len(after) or len(after) < 100]
        return odds + self._read(after, ahead[::-1], 0.0, forward=False)

    def is_italian(self, text_before: str, word: str, text_after: str = "") -> bool:
        """Whether `word` (or several) was typed as Italian, or could well have been."""
        context = self.context_odds(text_before, text_after)
        lows = [_fold(w) for w in _WORD_RE.findall(word)]
        # A short Italian word may as well be a slip in an English one: "ti" for "to", "sai" for "said"
        if context + sum(min(self._evidence(w), self.EVIDENCE_PER_LETTER * len(w)) for w in lows) > 0.0:
            return True
        return context > self.UNCLEAR_CONTEXT and all(self.is_word(w) and not self._is_english(w) for w in lows)

    # ------------------------------------------------------------------
    # Fixes
    # ------------------------------------------------------------------
    def candidates(self, word: str, text_after: str = "") -> List[Tuple[str, float]]:
        """Italian words `word` may be a misspelling of, best first, with the log-odds over leaving it alone."""
        low = _fold(word)
        # "perche'" is a way to type "perché" without the accent key, not a misspelling
        if self.is_word(low) or self._is_english(low) or text_after[:1] in ("'", "\u2019"):
            return []
        if any(ch.isupper() for ch in word[1:]) and not word.isupper():
            return []  # "dell'IKEA"
        prefix, rest = self._split_elision(low)
        if not rest.isalpha():
            return []
        accented = self._unaccented.get(strip_accents(rest))
        if accented:
            return [(prefix + accented, 5.0)]
        if len(rest) < self.MIN_FIX_LEN:
            return []
        found = []
        for s in self._symspell.lookup(rest, Verbosity.ALL, max_edit_distance=1):
            cost = self._distance(rest, s.term)
            score = 12.5 + math.log(s.count / self._total) - 2.85 * cost + (0.45 if s.term[0] == rest[0] else -1.0)
            found.append((prefix + s.term, score))
        return sorted(found, key=lambda c: c[1], reverse=True)[:5]

    def best_fix(self, word: str, text_after: str = "") -> Optional[Tuple[str, float, List[Tuple[str, float]]]]:
        """(replacement, confidence, candidates) for a clear misspelling. Confidence is the share of the best reading."""
        cands = self.candidates(word, text_after)
        if not cands:
            return None
        top = cands[0][1]
        rest = math.exp(-top) + sum(math.exp(s - top) for _, s in cands[1:])
        confidence = 1.0 / (1.0 + rest)
        needed = self.MIN_CONFIDENCE_CAPITALIZED if word[0].isupper() else self.MIN_CONFIDENCE
        return (cands[0][0], confidence, cands) if confidence >= needed else None
