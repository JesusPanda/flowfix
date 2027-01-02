"""Ultra-fast candidate generation + QWERTY/phonetic noisy-channel scoring."""

from __future__ import annotations

import math
import re
import sys
from array import array
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from functools import cached_property
from importlib import resources
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import jellyfish
from rapidfuzz import fuzz, process
from rapidfuzz.distance import OSA
from symspellpy import Verbosity
from symspellpy.abstract_distance_comparer import AbstractDistanceComparer
from symspellpy.editdistance import DistanceAlgorithm, EditDistance

from engine.compact import CompactCounts, CompactSymSpell
from engine.italian import Italian

# Physical QWERTY 2D key coordinates (row, col with slight stagger)
QWERTY_COORDS: Dict[str, Tuple[float, float]] = {
    "q": (0.0, 0.0), "w": (0.0, 1.0), "e": (0.0, 2.0), "r": (0.0, 3.0),
    "t": (0.0, 4.0), "y": (0.0, 5.0), "u": (0.0, 6.0), "i": (0.0, 7.0),
    "o": (0.0, 8.0), "p": (0.0, 9.0),
    "a": (1.0, 0.25), "s": (1.0, 1.25), "d": (1.0, 2.25), "f": (1.0, 3.25),
    "g": (1.0, 4.25), "h": (1.0, 5.25), "j": (1.0, 6.25), "k": (1.0, 7.25),
    "l": (1.0, 8.25),
    "z": (2.0, 0.75), "x": (2.0, 1.75), "c": (2.0, 2.75), "v": (2.0, 3.75),
    "b": (2.0, 4.75), "n": (2.0, 5.75), "m": (2.0, 6.75),
}

# Curated high-value real-word confusion sets (symmetric groups)
REAL_WORD_CONFUSION_GROUPS: List[Tuple[str, ...]] = [
    ("word", "world", "work"),
    ("now", "know", "not", "new"),
    ("where", "here", "were", "wear"),
    ("think", "thing", "thank"),
    ("from", "form"),
    ("their", "there", "they're"),
    ("then", "than"),
    ("to", "too", "two"),
    ("your", "you're"),
    ("its", "it's"),
    ("whose", "who's"),
    ("quiet", "quite", "quit"),
    ("lose", "loose", "loss"),
    ("affect", "effect"),
    ("allowed", "aloud"),
    ("weather", "whether"),
    ("accept", "except"),
    ("advice", "advise"),
    ("allusion", "illusion"),
    ("angel", "angle"),
    ("bare", "bear"),
    ("brake", "break"),
    ("buy", "by", "bye"),
    ("capital", "capitol"),
    ("casual", "causal"),
    ("choose", "chose"),
    ("cite", "site", "sight"),
    ("coarse", "course"),
    ("complement", "compliment"),
    ("council", "counsel"),
    ("desert", "dessert"),
    ("device", "devise"),
    ("does", "dose"),
    ("dual", "duel"),
    ("elicit", "illicit"),
    ("ensure", "insure", "assure"),
    ("farther", "further"),
    ("fewer", "less"),
    ("flour", "flower"),
    ("forth", "fourth"),
    ("hear", "here"),
    ("hole", "whole"),
    ("hour", "our", "are"),
    ("idle", "idol", "ideal"),
    ("in", "is", "it", "if", "on"),
    ("know", "no"),
    ("later", "latter"),
    ("lead", "led"),
    ("lessen", "lesson"),
    ("lie", "lay"),
    ("lightning", "lightening"),
    ("mail", "male"),
    ("main", "mane"),
    ("manager", "manger"),
    ("meat", "meet"),
    ("medal", "metal", "meddle"),
    ("miner", "minor"),
    ("moral", "morale"),
    ("morning", "mourning"),
    ("of", "off", "or", "on"),
    ("one", "won", "own"),
    ("pair", "pear", "pare"),
    ("passed", "past"),
    ("patience", "patients"),
    ("peace", "piece"),
    ("peak", "peek", "pique"),
    ("pedal", "petal", "peddle"),
    ("personal", "personnel"),
    ("plain", "plane"),
    ("pole", "poll"),
    ("pore", "pour", "poor"),
    ("pray", "prey"),
    ("precede", "proceed"),
    ("presence", "presents"),
    ("principal", "principle"),
    ("profit", "prophet"),
    ("public", "pubic"),
    ("rain", "reign", "rein"),
    ("raise", "raze", "rise"),
    ("read", "red"),
    ("right", "write", "rite"),
    ("road", "rode", "rowed"),
    ("role", "roll", "rule"),
    ("root", "route"),
    ("sail", "sale"),
    ("scene", "seen"),
    ("sea", "see"),
    ("seam", "seem"),
    ("sense", "since"),
    ("sew", "so", "sow"),
    ("shear", "sheer"),
    ("shone", "shown"),
    ("sole", "soul"),
    ("some", "sum"),
    ("son", "sun"),
    ("stair", "stare"),
    ("stake", "steak"),
    ("stationary", "stationery"),
    ("steal", "steel"),
    ("suite", "sweet"),
    ("tail", "tale"),
    ("taught", "taut"),
    ("team", "teem"),
    ("threw", "through", "thorough", "though", "thought"),
    ("throne", "thrown"),
    ("tide", "tied"),
    ("trail", "trial"),
    ("vain", "vane", "vein"),
    ("vary", "very"),
    ("waist", "waste"),
    ("wait", "weight"),
    ("waive", "wave"),
    ("ware", "wear", "where"),
    ("way", "weigh"),
    ("weak", "week"),
    ("which", "witch", "wish", "with"),
    ("who", "how"),
    ("wood", "would"),
    ("worn", "warn"),
    ("definitely", "defiantly"),
    ("want", "went", "wont"),
    ("well", "will", "wall"),
    ("what", "that", "want"),
    ("then", "them", "the", "they", "this"),
    ("and", "an", "add", "end", "sand"),
    ("for", "four", "far", "from"),
    ("has", "had", "was", "as"),
    ("his", "is", "this"),
    ("her", "here", "he"),
    ("can", "car", "cat"),
    ("out", "our", "put"),
    ("use", "used", "user"),
    ("make", "made", "take"),
    ("file", "fill", "find", "fine"),
    ("code", "mode", "node", "core"),
    ("data", "date"),
    ("test", "text", "best", "rest"),
    ("cache", "cash", "catch"),
    ("model", "modal", "module"),
    ("kernel", "colonel"),
    ("script", "strip"),
    ("build", "built"),
    ("run", "ran", "fun"),
    ("set", "sit", "get"),
    ("but", "put", "cut"),
    ("not", "now", "nor"),
    ("you", "your"),
    ("are", "our"),
    ("been", "being"),
    ("doing", "going"),
    ("being", "begin"),
    ("though", "through", "thought"),
    ("maybe", "may be"),
    ("everyday", "every day"),
    ("anymore", "any more"),
]

# Non-word merged phrases (always non-words; should NOT be treated as valid dictionary words!)
MERGED_WORD_SPLITS: Dict[str, str] = {
    "alot": "a lot",
    "everytime": "every time",
    "infront": "in front",
    "atleast": "at least",
    "infact": "in fact",
    "aswell": "as well",
    "nevermind": "never mind",
    "thankyou": "thank you",
    "eachother": "each other",
    "incase": "in case",
    "ofcourse": "of course",
    "noone": "no one",
}

# Common contractions missing apostrophes (always easy wins)
APOSTROPHE_FIXES: Dict[str, str] = {
    "dont": "don't", "doesnt": "doesn't", "didnt": "didn't",
    "cant": "can't", "couldnt": "couldn't", "wouldnt": "wouldn't", "shouldnt": "shouldn't",
    "wont": "won't", "isnt": "isn't", "arent": "aren't", "wasnt": "wasn't", "werent": "weren't",
    "hasnt": "hasn't", "havent": "haven't", "hadnt": "hadn't",
    "im": "I'm", "ive": "I've", "iv": "I've", "id": "I'd", "ill": "I'll",
    "youre": "you're", "youve": "you've", "youd": "you'd", "youll": "you'll",
    "theyre": "they're", "theyve": "they've", "theyd": "they'd", "theyll": "they'll",
    "weve": "we've", "hes": "he's", "shes": "she's", "thats": "that's",
    "theres": "there's", "heres": "here's", "whats": "what's", "whos": "who's",
    "wheres": "where's", "whens": "when's", "hows": "how's", "lets": "let's",
    "couldve": "could've", "wouldve": "would've", "shouldve": "should've",
    "mightve": "might've", "mustve": "must've", "yall": "y'all",
}


def qwerty_sub_cost(a: str, b: str) -> float:
    """Substitution cost weighted by physical QWERTY key proximity (0.42..1.15)."""
    if a == b:
        return 0.0
    ca = QWERTY_COORDS.get(a)
    cb = QWERTY_COORDS.get(b)
    if ca is None or cb is None:
        return 1.0
    dist = math.hypot(ca[0] - cb[0], ca[1] - cb[1])
    if dist <= 1.15:
        return 0.42  # directly adjacent key
    if dist <= 1.65:
        return 0.65  # diagonal neighbor
    if dist <= 2.3:
        return 0.88
    return 1.08


# Every letter pair, precomputed. Pairs outside a-z cost a flat 1.0.
_SUB_COST: Dict[str, Dict[str, float]] = {
    a: {b: qwerty_sub_cost(a, b) for b in QWERTY_COORDS} for a in QWERTY_COORDS
}
_NO_SUB_COST: Dict[str, float] = {}


def _indel_costs(s: str) -> List[float]:
    """Cost of deleting/inserting each character: a repeat of its left neighbour is cheap.

    'flaggs' -> 'flags' (accidental double press) and 'basicaly' -> 'basically' (dropped double letter).
    """
    return [0.38 if i and s[i] == s[i - 1] else 0.90 for i in range(len(s))]


def weighted_damerau_levenshtein(typed: str, cand: str) -> float:
    """QWERTY-weighted Damerau-Levenshtein distance with cheap doubled/dropped repeats."""
    s1 = typed.lower()
    s2 = cand.lower()
    if s1 == s2:
        return 0.0
    n, m = len(s1), len(s2)
    # Fast upper-bound prune if lengths differ massively
    if abs(n - m) > 4:
        return float(abs(n - m) + 2)

    del_costs = _indel_costs(s1)
    ins_costs = _indel_costs(s2)
    row = [0.0]
    for cost in ins_costs:
        row.append(row[-1] + cost)
    before_previous: List[float] = []
    previous = row

    for i in range(n):
        c1 = s1[i]
        del_cost = del_costs[i]
        subs = _SUB_COST.get(c1, _NO_SUB_COST)
        c1_before = s1[i - 1] if i else ""
        c2_before = ""
        left = previous[0] + del_cost
        row = [left]
        for j in range(m):
            c2 = s2[j]
            best = previous[j] if c1 == c2 else previous[j] + subs.get(c2, 1.0)
            cost = previous[j + 1] + del_cost
            if cost < best:
                best = cost
            cost = left + ins_costs[j]
            if cost < best:
                best = cost
            # Adjacent transposition ('reasehrh', 'actaul', 'writtne')
            if c1 == c2_before and c1_before == c2:
                cost = before_previous[j - 1] + 0.52
                if cost < best:
                    best = cost
            row.append(best)
            left = best
            c2_before = c2
        before_previous, previous = previous, row

    return previous[m]


def phonetic_key(word: str) -> str:
    """Compute fast Metaphone phonetic code."""
    try:
        return jellyfish.metaphone(word)
    except Exception:
        return ""


class _FastOSA(AbstractDistanceComparer):
    """The distance SymSpell uses by default, computed by rapidfuzz in C++ instead of in Python."""

    def distance(self, string_1: str, string_2: str, max_distance: int) -> int:
        dist = OSA.distance(string_1, string_2, score_cutoff=max_distance)
        return dist if dist <= max_distance else -1


# Words are typed again and again, so remember what was generated for the most recent ones.
_CACHE_SIZE = 4096
_POOL_CACHE_SIZE = 256

# From this length on, a word has room for several slips and still points at one word ("missundestedating").
LONG_WORD = 9


@dataclass(frozen=True)
class Candidate:
    word: str
    channel_logp: float
    freq_logp: float
    edit_dist: float
    phonetic_match: bool
    is_original: bool
    source: str


class CandidateGenerator:
    """Sub-millisecond multi-source candidate generator & noisy-channel scorer."""

    def __init__(self, max_symspell_dist: int = 2) -> None:
        # What SymSpell may suggest. `word_freq` also has words that are known but never suggested.
        suggestable: Dict[str, int] = {}
        dict_path = str(resources.files("symspellpy").joinpath("frequency_dictionary_en_82_765.txt"))
        with open(dict_path, encoding="utf-8-sig") as f:
            for line in f:
                w, cnt = line.split()
                suggestable[w] = suggestable.get(w, 0) + int(cnt)

        self.word_freq: Dict[str, int] = dict(suggestable)
        # Ensure common English contractions are in the dictionary
        for c_word in APOSTROPHE_FIXES.values():
            low = c_word.lower()
            if low not in self.word_freq:
                self.word_freq[low] = 5_000_000

        # Google n-gram dictionary counts "cannot" mostly as "can not", leaving "cannot" looking rare
        self.word_freq["cannot"] = max(self.word_freq.get("cannot", 0), 100_000_000)

        # Supplement bundled dictionary with missing US spellings ("favorite", "tumor") and modern terms
        extra_path = Path(__file__).parent / "extra_words.txt"
        if extra_path.exists():
            for line in extra_path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) == 2:
                    w, cnt_i = parts[0], int(parts[1])
                    if self.word_freq.get(w, 0) < cnt_i:
                        self.word_freq[w] = cnt_i
                        suggestable[w] = suggestable.get(w, 0) + cnt_i

        # Real words too rare to suggest, which only need to be left alone ("storylines", "extracellular")
        valid_path = Path(__file__).parent / "valid_words.txt"
        valid = valid_path.read_text(encoding="utf-8").split() if valid_path.exists() else []
        self.valid_words = CompactCounts((w, 1) for w in valid)

        self.symspell = CompactSymSpell(
            suggestable,
            max_dictionary_edit_distance=max_symspell_dist,
            distance_comparer=EditDistance(DistanceAlgorithm.USER_PROVIDED, _FastOSA()),
        )

        # Bigram counts back generalized split search and split-phrase priors
        self.bigram_freq = CompactCounts(())
        try:
            bg_path = str(resources.files("symspellpy").joinpath("frequency_bigramdictionary_en_243_342.txt"))
            with open(bg_path, encoding="utf-8-sig") as f:
                self.bigram_freq = CompactCounts((f"{a} {b}", int(cnt)) for a, b, cnt in map(str.split, f))
        except Exception:
            pass

        self.total_freq: float = float(sum(self.word_freq.values())) or 1.0
        self.known_words = self.word_freq.keys()
        # High-frequency vocabulary subset (top 55k words) for rapid 3-edit fallback & phonetics
        sorted_words = sorted(self.word_freq.items(), key=lambda kv: kv[1], reverse=True)
        self.top_vocab: List[str] = [w for w, _ in sorted_words[:55_000]]

        # Phonetic index (Metaphone -> top words)
        self.phonetic_index: Dict[str, List[str]] = defaultdict(list)
        self._phonetic_keys: Dict[str, str] = {}
        # Frequency ranks by (first letter, length), so the fuzzy fallback never scans the whole vocabulary
        self._rank_buckets: Dict[Tuple[str, int], array] = defaultdict(lambda: array("i"))
        for rank, w in enumerate(self.top_vocab):
            # Many words sound alike, so keep each key only once
            pk = self._phonetic_keys[w] = sys.intern(phonetic_key(w))
            if pk and len(self.phonetic_index[pk]) < 12:
                self.phonetic_index[pk].append(w)
            self._rank_buckets[w[0], len(w)].append(rank)
        self._pool_cache: OrderedDict[Tuple[str, str, int], List[str]] = OrderedDict()
        self._generate_cache: OrderedDict[Tuple[str, int, bool], Tuple[bool, List[Candidate]]] = OrderedDict()

        # Real-word confusion lookup
        self.confusion_map: Dict[str, Set[str]] = defaultdict(set)
        for group in REAL_WORD_CONFUSION_GROUPS:
            for w in group:
                for other in group:
                    if other != w:
                        self.confusion_map[w].add(other)

        # Personal confusion table learned from user backspaces: typed -> {replacement: weighted_count}
        self.personal_confusions: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        # Vault terms (boosted in frequency and protected for non-words only)
        self.vault_terms: Set[str] = set()
        self.vault_lower_map: Dict[str, str] = {}
        self.vault_protected_non_words: Set[str] = set()
        self.custom_protected: Set[str] = set()

    def set_vault_terms(
        self,
        terms: Iterable[str],
        protect_non_words: bool = True,
        custom_always_protect: Optional[Iterable[str]] = None,
    ) -> int:
        """Register vault terms (splitting multi-word titles and slash tags).

        Non-word terms from titles/aliases/tags are protected & boosted; dictionary words
        are NEVER protected from titles/aliases/tags so a note named 'World' won't break
        real-word correction. Only `custom_always_protect` protects any word unconditionally.
        """
        def _extract_tokens(items: Iterable[str]) -> Set[str]:
            out: Set[str] = set()
            for raw in items:
                s = (raw or "").strip()
                if not s or len(s) < 2:
                    continue
                out.add(s)
                for part in re.split(r"[\s/_|:]+", s):
                    part = part.strip(".,;:!?\"'()[]{}")
                    if len(part) >= 2:
                        out.add(part)
            return out

        extracted = _extract_tokens(terms)
        self._generate_cache.clear()  # Vault terms count as known words
        self.vault_terms = extracted if protect_non_words else set()
        self.vault_lower_map = {t.lower(): t for t in extracted}
        # Only non-dictionary vault tokens should be protected from spell-checking
        self.vault_protected_non_words: Set[str] = {
            t for t in self.vault_terms if not self._in_dict(t.lower())
        }
        if custom_always_protect is not None:
            self.custom_protected: Set[str] = _extract_tokens(custom_always_protect)
        elif not hasattr(self, "custom_protected"):
            self.custom_protected = set()
        return len(extracted) + len(self.custom_protected)

    def record_personal_correction(self, typed: str, corrected: str, weight: float = 1.0) -> None:
        t = typed.lower().strip()
        c = corrected.strip()
        # Only learn targets that are real words or capitalized names, never partial-backspace typos.
        if t and c and t != c.lower() and (self.is_known_word(c) or c[0].isupper()):
            self.personal_confusions[t][c] = self.personal_confusions[t].get(c, 0.0) + weight

    def _phonetic(self, word: str) -> str:
        key = self._phonetic_keys.get(word)
        return phonetic_key(word) if key is None else key

    def _fuzzy_pool(self, low: str) -> List[str]:
        """Top-vocabulary words of similar length that start with either of the first two letters, by frequency."""
        first, second = sorted(low[:2])
        key = (first, second, len(low))
        pool = self._pool_cache.get(key)
        if pool is None:
            ranks: List[int] = []
            span = 3 if len(low) >= LONG_WORD else 2
            for ch in {first, second}:
                for length in range(max(3, len(low) - span), len(low) + span + 1):
                    ranks += self._rank_buckets.get((ch, length), ())
            ranks.sort()
            pool = self._pool_cache[key] = [self.top_vocab[r] for r in ranks]
            if len(self._pool_cache) > _POOL_CACHE_SIZE:
                self._pool_cache.popitem(last=False)
        else:
            self._pool_cache.move_to_end(key)
        return pool

    @cached_property
    def italian(self) -> Italian:
        return Italian(self.word_freq, self._in_dict, weighted_damerau_levenshtein)

    def _in_dict(self, low: str) -> bool:
        return (low in self.known_words and self.word_freq.get(low, 0) >= 3_000) or low in self.confusion_map

    def is_known_word(self, word: str) -> bool:
        low = word.lower()
        if self._in_dict(low) or self.valid_words.get(low):
            return True
        if low in self.vault_lower_map:
            return True
        # Possessive "'s"
        if low.endswith("'s") and (self._in_dict(low[:-2]) or self.valid_words.get(low[:-2])):
            return True
        # Valid hyphenated compounds (e.g. "follow-up", "real-word", "co-authored", "on-call", "read-only")
        if "-" in low:
            parts = [p for p in low.split("-") if p]
            valid_prefixes = {"co", "re", "pre", "non", "sub", "multi", "auto", "semi", "post", "self", "anti", "inter", "super", "over", "under", "un", "de", "bi", "tri", "micro", "macro", "cross", "mid", "ex"}
            if len(parts) >= 2 and all(self._in_dict(p) or p in valid_prefixes for p in parts):
                return True
        # Safe productive English morphology (e.g. "benchmarked", "reranking", "recomputing")
        if len(low) >= 7:
            for suf in ("ed", "ing"):
                if low.endswith(suf) and len(low) - len(suf) >= 5:
                    stem = low[: -len(suf)]
                    if self.word_freq.get(stem, 0) >= 500_000:
                        return True
            for pre in ("re", "un", "pre", "non", "sub", "de", "multi", "auto", "micro", "hyper"):
                if low.startswith(pre) and len(low) - len(pre) >= 5:
                    rest = low[len(pre) :]
                    if self.word_freq.get(rest, 0) >= 500_000:
                        return True
        return False

    def _freq_logp(self, word: str) -> float:
        low = word.lower()
        if " " in low:
            # Split phrase: prefer observed bigram frequency when available, else component product
            bg = self.bigram_freq.get(low)
            if bg:
                return math.log(bg / self.total_freq)
            parts = low.split()
            return sum(self._freq_logp(p) for p in parts) - 1.5
        cnt = self.word_freq.get(low, 10_000)
        return math.log((cnt + 100.0) / self.total_freq)

    def _channel_logp(
        self,
        typed: str,
        cand: str,
        is_known: bool,
        phonetic_match: bool,
        personal_count: int = 0,
        distance: Optional[float] = None,
    ) -> Tuple[float, float]:
        """Compute log P_typo(typed | cand) and weighted edit distance."""
        t_low = typed.lower()
        c_low = cand.lower()
        if t_low == c_low:
            # Staying as typed: high prior if known word, calibrated penalty if non-word
            # (paired with -14.0 OOV MLM floor -> -22.5 total: fixes 3-edit typos without
            # forcing garbage guesses on unknown units/abbreviations!)
            return (0.0 if is_known else -8.5), 0.0

        # Handle merged-word split like "alot" -> "a lot", "everytime" -> "every time"
        if " " in c_low and c_low.replace(" ", "") == t_low:
            return -0.75, 0.45

        # Space inserted/dropped, possibly with one more slip ("ofhte" -> "of the", "to gethr" -> "together")
        if (" " in c_low) != (" " in t_low):
            d = weighted_damerau_levenshtein(t_low.replace(" ", ""), c_low.replace(" ", ""))
            return -0.75 - 2.85 * d, 0.45 + d

        # Handle missing apostrophe like "dont" -> "don't", "iv" -> "I've"
        if c_low.replace("'", "") == t_low or (t_low in APOSTROPHE_FIXES and APOSTROPHE_FIXES[t_low].lower() == c_low):
            return -0.65, 0.35

        w_dist = weighted_damerau_levenshtein(t_low, c_low) if distance is None else distance
        # Exact phonetic matches (e.g. 'kash'->'cache', 'enuff'->'enough', 'eksport'->'export')
        # should not be crushed by raw character distance; let the context LM decide!
        eff_dist = min(w_dist, 1.25) if (phonetic_match and not is_known) else w_dist
        # Base exponential decay on weighted keyboard edit distance
        logp = -2.85 * eff_dist

        # First-letter match is a strong human-typing signal
        if t_low and c_low and t_low[0] == c_low[0]:
            logp += 0.45

        # Phonetic match bonus
        if phonetic_match:
            logp += 1.0 if is_known else 1.25

        # Personal backspace-learned bonus (require >= 2 sightings to override a real word!)
        if personal_count > 0:
            if not is_known or personal_count >= 2.0:
                logp += min(3.5, 1.5 + 0.8 * math.log1p(personal_count))

        return logp, w_dist

    def generate(
        self,
        typed: str,
        max_candidates: int = 20,
        include_real_word_neighbors: bool = True,
    ) -> Tuple[bool, List[Candidate]]:
        """Generate ranked candidates (always including `typed` itself). Treat the candidates as read-only."""
        low = typed.lower()
        # What the user taught us changes over time and is rare, so those words are never cached.
        if self.personal_confusions.get(low):
            return self._generate(low, max_candidates, include_real_word_neighbors)
        key = (low, max_candidates, include_real_word_neighbors)
        cached = self._generate_cache.get(key)
        if cached is None:
            cached = self._generate_cache[key] = self._generate(*key)
            if len(self._generate_cache) > _CACHE_SIZE:
                self._generate_cache.popitem(last=False)
        else:
            self._generate_cache.move_to_end(key)
        is_known, candidates = cached
        return is_known, list(candidates)

    def _generate(
        self,
        low: str,
        max_candidates: int,
        include_real_word_neighbors: bool,
    ) -> Tuple[bool, List[Candidate]]:
        is_known = self.is_known_word(low)
        cand_sources: Dict[str, str] = {low: "original"}

        # 0. Personal backspace confusions
        if low in self.personal_confusions:
            for corr in self.personal_confusions[low]:
                cand_sources.setdefault(corr.lower(), "personal")

        # 1. Missing apostrophe contraction or merged-word split
        if low in APOSTROPHE_FIXES:
            cand_sources.setdefault(APOSTROPHE_FIXES[low].lower(), "apostrophe")
        if low in MERGED_WORD_SPLITS:
            cand_sources.setdefault(MERGED_WORD_SPLITS[low].lower(), "split")

        # 2. Curated real-word / split-merge confusions
        if low in self.confusion_map:
            for alt in self.confusion_map[low]:
                cand_sources.setdefault(alt.lower(), "confusion")

        # 3. SymSpell lookup
        if not is_known:
            # Non-word: full distance-2 lookup
            for s in self.symspell.lookup(low, Verbosity.ALL, max_edit_distance=2):
                if len(cand_sources) < 80:
                    cand_sources.setdefault(s.term, "symspell_d2")
        elif include_real_word_neighbors:
            # Known word: only close distance-1 neighbors >= 2 chars (avoids turning 'it'/'in' into 'i'/'a')
            for s in self.symspell.lookup(low, Verbosity.ALL, max_edit_distance=1):
                if s.term != low and len(s.term) >= 2 and s.count >= 500_000:
                    cand_sources.setdefault(s.term, "symspell_d1")

        # 4. Phonetic candidates (crucial for 'kash' -> 'cache', 'invisioning' -> 'envisioning')
        pk = self._phonetic(low)
        if pk and (not is_known or len(low) >= 3):
            for pw in self.phonetic_index.get(pk, [])[:8]:
                if abs(len(pw) - len(low)) <= 3:
                    cand_sources.setdefault(pw, "phonetic")

        # 5. Fast 3-edit fuzzy fallback for mangled non-words (e.g. 'reasehrh' -> 'research',
        # 'comontines' -> 'components') ONLY when SymSpell d<=2 didn't already find a strong d<=1 match!
        distances: Dict[str, float] = {}
        if not is_known and len(low) >= 5:
            has_close_d1 = False
            for cw in cand_sources:
                if cw != low:
                    dist = distances[cw] = weighted_damerau_levenshtein(low, cw)
                    if dist <= 0.85:
                        has_close_d1 = True
                        break
            if not has_close_d1:
                # Fast pre-filter: similar length and first letter in the top 55k vocab (catches inflected words like 'compromising')
                pool = self._fuzzy_pool(low)
                fuzzy_hits = process.extract(
                    low,
                    pool,
                    scorer=fuzz.ratio,
                    limit=16 if len(low) >= LONG_WORD else 8,
                    score_cutoff=62.0,
                )
                for match_word, _score, _idx in fuzzy_hits:
                    cand_sources.setdefault(match_word, "fuzzy_d3")

        # 6. Generalized space-split check for unknown concatenated words ("ofthe" -> "of the", "ofhte" -> "of the")
        if not is_known and len(low) >= 4:
            for phrase in self._generalized_splits(low):
                cand_sources.setdefault(phrase, "split")

        # Score all candidates with the noisy-channel + frequency prior
        candidates: List[Candidate] = []
        for cw, src in cand_sources.items():
            is_orig = cw == low
            c_pk = self._phonetic(cw) if " " not in cw else ""
            p_match = bool(pk and c_pk and pk == c_pk)
            p_cnt = self.personal_confusions.get(low, {}).get(cw, 0)
            ch_logp, w_dist = self._channel_logp(low, cw, is_known, p_match, p_cnt, distances.get(cw))
            f_logp = self._freq_logp(cw)
            candidates.append(
                Candidate(
                    word=cw,
                    channel_logp=ch_logp,
                    freq_logp=f_logp,
                    edit_dist=w_dist,
                    phonetic_match=p_match,
                    is_original=is_orig,
                    source=src,
                )
            )

        # Keep original always, plus top (max_candidates - 1) by prior (channel + 0.35 * freq)
        orig = [c for c in candidates if c.is_original]
        others = [c for c in candidates if not c.is_original]
        others.sort(key=lambda c: c.channel_logp + 0.35 * c.freq_logp, reverse=True)
        selected = orig + others[: max(1, max_candidates - 1)]
        return is_known, selected

    # ------------------------------------------------------------------
    # Generalized split & adjacent-token merge candidates
    # ------------------------------------------------------------------
    MIN_PART_FREQ = 250_000

    def _generalized_splits(self, low: str, limit: int = 4) -> List[str]:
        """Best two-word readings of an unknown run-on token, exact or with one slip on one side."""
        wf, bf, floor = self.word_freq, self.bigram_freq, self.MIN_PART_FREQ
        scored: Dict[str, float] = {}

        def consider(a: str, b: str, penalty: float) -> None:
            phrase = f"{a} {b}"
            bg = bf.get(phrase)
            if bg is None:
                # Without bigram evidence only accept two ordinary words, never "th", "al", "ing" fragments
                shortest, rarest = min(len(a), len(b)), min(wf.get(a, 0), wf.get(b, 0))
                if penalty or shortest < 3 or (rarest < 2_000_000 and shortest < 4):
                    return
                sc = self._freq_logp(phrase)
            else:
                sc = math.log(bg / self.total_freq)
            sc -= penalty
            if sc > scored.get(phrase, -1e9):
                scored[phrase] = sc

        for i in range(1, len(low)):
            a, b = low[:i], low[i:]
            if (len(a) == 1 and a not in "ai") or len(b) < 2:
                continue
            if wf.get(a, 0) >= floor and wf.get(b, 0) >= floor:
                consider(a, b, 0.0)
        if not scored and len(low) >= 5:
            for i in range(2, len(low) - 1):
                a, b = low[:i], low[i:]
                if wf.get(a, 0) >= floor:
                    for s in self.symspell.lookup(b, Verbosity.CLOSEST, max_edit_distance=1)[:4]:
                        consider(a, s.term, 3.0)
                if wf.get(b, 0) >= floor:
                    for s in self.symspell.lookup(a, Verbosity.CLOSEST, max_edit_distance=1)[:4]:
                        consider(s.term, b, 3.0)
        return sorted(scored, key=scored.__getitem__, reverse=True)[:limit]

    def make_candidate(self, typed: str, cand: str, is_known: bool, source: str) -> Candidate:
        low, cw = typed.lower(), cand.lower()
        p_match = bool(
            " " not in cw
            and " " not in low
            and self._phonetic(low)
            and self._phonetic(low) == self._phonetic(cw)
        )
        p_cnt = self.personal_confusions.get(low, {}).get(cw, 0)
        ch_logp, w_dist = self._channel_logp(low, cw, is_known, p_match, p_cnt)
        return Candidate(cw, ch_logp, self._freq_logp(cw), w_dist, p_match, cw == low, source)

    def merge_candidates(self, a: str, b: str) -> Optional[Tuple[bool, List[Candidate]]]:
        """Candidates for typed pair "a b" having been one word; None when no merge is plausible.

        When one side is a non-word, its ordinary single-word repairs compete with the merge, so
        "the bokk" stays a job for word correction while "to gether" merges.
        """
        a, b = a.lower(), b.lower()
        joined = a + b
        if len(joined) < 4 or not (a.isalpha() and b.isalpha()):
            return None
        ka, kb = self.is_known_word(a) or a in ("a", "i"), self.is_known_word(b) or b in ("a", "i")
        both_known = ka and kb
        merged: List[str] = []
        if self.word_freq.get(joined, 0) >= self.MIN_PART_FREQ:
            merged.append(joined)
        elif not both_known and len(joined) >= 6:
            merged = [
                s.term
                for s in self.symspell.lookup(joined, Verbosity.CLOSEST, max_edit_distance=1)
                if s.count >= self.MIN_PART_FREQ
            ][:3]
        if not merged:
            return None
        phrase = f"{a} {b}"
        cands = [self.make_candidate(phrase, phrase, both_known, "original")]
        cands += [self.make_candidate(phrase, w, both_known, "merge") for w in merged]
        if not both_known:
            alts_a = [a] if ka else [c.word for c in self.generate(a, 4)[1] if not c.is_original and " " not in c.word][:3]
            alts_b = [b] if kb else [c.word for c in self.generate(b, 4)[1] if not c.is_original and " " not in c.word][:3]
            pairs = [f"{x} {y}" for x in alts_a for y in alts_b][:4]
            cands += [self.make_candidate(phrase, p, both_known, "merge_rival") for p in pairs if p != phrase]
        return both_known, cands
