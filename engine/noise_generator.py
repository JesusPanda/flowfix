"""Fast, deterministic, high-realism synthetic fast-typing noise generator.

Generates realistic English autocorrect training/evaluation pairs mirroring
natural fast-typing errors:
  - Physical QWERTY keyboard adjacency substitutions (weighted by key distance)
  - Adjacent-letter transpositions (fast-hand slips)
  - Accidental double-presses & dropped-letter deletions
  - Phonetic substitutions (ph<->f, tion<->shun, ie<->ei, ck<->k, etc.)
  - Curated real-word confusion pairs (120+ pairs: word<->world, now<->know, ...)
  - Clean-sentence preservation probability (default 0.30)
  - Automatic protection of proper nouns, numbers, URLs, inline code,
    Markdown/wikilinks, hashtags, file paths/extensions, and casual slang.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# Physical QWERTY keyboard coordinates (row-staggered in key-width units)
# ---------------------------------------------------------------------------
_QWERTY_ROWS: List[Tuple[str, float]] = [
    ("qwertyuiop", 0.0),
    ("asdfghjkl", 0.25),
    ("zxcvbnm", 0.75),
]

QWERTY_COORDS: Dict[str, Tuple[float, float]] = {}
for _r_idx, (_row, _offset) in enumerate(_QWERTY_ROWS):
    for _c_idx, _ch in enumerate(_row):
        QWERTY_COORDS[_ch] = (_c_idx + _offset, float(_r_idx))


def _build_qwerty_neighbors(max_dist: float = 1.6) -> Dict[str, List[Tuple[str, float]]]:
    """Precompute inverse-distance weighted QWERTY neighbors for each letter."""
    neighbors: Dict[str, List[Tuple[str, float]]] = {}
    for ch, (x1, y1) in QWERTY_COORDS.items():
        opts: List[Tuple[str, float]] = []
        for other, (x2, y2) in QWERTY_COORDS.items():
            if other == ch:
                continue
            dist = math.hypot(x1 - x2, y1 - y2)
            if dist <= max_dist:
                # Closer keys get much higher weight (1 / dist^2)
                weight = 1.0 / (dist * dist)
                opts.append((other, weight))
        neighbors[ch] = opts
    return neighbors


QWERTY_NEIGHBORS: Dict[str, List[Tuple[str, float]]] = _build_qwerty_neighbors()

# ---------------------------------------------------------------------------
# Phonetic substitution patterns: (pattern, replacement, bidirectional)
# ---------------------------------------------------------------------------
PHONETIC_RULES: List[Tuple[str, str]] = [
    ("ph", "f"),
    ("f", "ph"),
    ("tion", "shun"),
    ("sion", "zhun"),
    ("cion", "shun"),
    ("tial", "shal"),
    ("cial", "shal"),
    ("ie", "ei"),
    ("ei", "ie"),
    ("ck", "k"),
    ("que", "k"),
    ("qu", "kw"),
    ("wr", "r"),
    ("kn", "n"),
    ("gn", "n"),
    ("mb", "m"),
    ("sc", "s"),
    ("ce", "se"),
    ("ci", "si"),
    ("ch", "sh"),
    ("sh", "ch"),
    ("c", "k"),
    ("cache", "kash"),
    ("envision", "invision"),
    ("sub", "sum"),
    ("ex", "eks"),
    ("x", "ks"),
    ("oo", "u"),
    ("ee", "ea"),
    ("ea", "ee"),
    ("ai", "ay"),
    ("ou", "ow"),
    ("gh", "f"),
    ("dg", "j"),
    ("ge", "j"),
    ("ence", "ance"),
    ("ance", "ence"),
    ("ible", "able"),
    ("able", "ible"),
    ("ary", "ery"),
    ("ery", "ary"),
    ("ize", "ise"),
    ("ise", "ize"),
    ("ous", "us"),
    ("ment", "mint"),
    ("tious", "shus"),
    ("cious", "shus"),
    ("ough", "off"),
    ("eigh", "ay"),
    ("wh", "w"),
    ("w", "wh"),
]

# ---------------------------------------------------------------------------
# Curated real-word confusion pairs (120+ distinct bidirectional/directional)
# Mapping: clean_lowercase_word -> list of realistic real-word typo variants
# ---------------------------------------------------------------------------
REAL_WORD_CONFUSIONS: Dict[str, List[str]] = {
    # Core high-frequency fast-typing slips
    "word": ["world"],
    "world": ["word"],
    "now": ["know", "not"],
    "know": ["now", "known"],
    "where": ["here", "were"],
    "here": ["where", "hear"],
    "hear": ["here"],
    "think": ["thing"],
    "thing": ["think"],
    "from": ["form"],
    "form": ["from"],
    "their": ["there", "they're"],
    "there": ["their", "they're"],
    "they're": ["their", "there"],
    "than": ["then"],
    "then": ["than"],
    "too": ["to", "two"],
    "to": ["too", "two"],
    "two": ["to", "too"],
    "quite": ["quiet"],
    "quiet": ["quite"],
    "loose": ["lose"],
    "lose": ["loose"],
    "effect": ["affect"],
    "affect": ["effect"],
    "whether": ["weather"],
    "weather": ["whether"],
    "it's": ["its"],
    "its": ["it's"],
    "rule": ["role"],
    "role": ["rule"],
    "does": ["dose"],
    "dose": ["does"],
    "angle": ["angel"],
    "angel": ["angle"],
    "trial": ["trail"],
    "trail": ["trial"],
    "manager": ["manger"],
    "manger": ["manager"],
    "public": ["pubic"],
    "pubic": ["public"],
    "causal": ["casual"],
    "casual": ["causal"],
    "dessert": ["desert"],
    "desert": ["dessert"],
    "principle": ["principal"],
    "principal": ["principle"],
    "definitely": ["defiantly"],
    "defiantly": ["definitely"],
    # Homophones & common near-misses
    "your": ["you're"],
    "you're": ["your"],
    "whose": ["who's"],
    "who's": ["whose"],
    "accept": ["except"],
    "except": ["accept"],
    "advice": ["advise"],
    "advise": ["advice"],
    "allowed": ["aloud"],
    "aloud": ["allowed"],
    "altar": ["alter"],
    "alter": ["altar"],
    "bear": ["bare"],
    "bare": ["bear"],
    "brake": ["break"],
    "break": ["brake"],
    "breath": ["breathe"],
    "breathe": ["breath"],
    "buy": ["by", "bye"],
    "by": ["buy"],
    "capital": ["capitol"],
    "capitol": ["capital"],
    "cite": ["site", "sight"],
    "site": ["cite", "sight"],
    "sight": ["site", "cite"],
    "coarse": ["course"],
    "course": ["coarse"],
    "complement": ["compliment"],
    "compliment": ["complement"],
    "council": ["counsel"],
    "counsel": ["council"],
    "dairy": ["diary"],
    "diary": ["dairy"],
    "decent": ["descent", "dissent"],
    "descent": ["decent"],
    "device": ["devise"],
    "devise": ["device"],
    "die": ["dye"],
    "elicit": ["illicit"],
    "ensure": ["insure", "assure"],
    "insure": ["ensure"],
    "assure": ["ensure"],
    "farther": ["further"],
    "further": ["farther"],
    "flour": ["flower"],
    "flower": ["flour"],
    "for": ["four", "fore"],
    "four": ["for"],
    "forth": ["fourth"],
    "fourth": ["forth"],
    "heal": ["heel"],
    "heel": ["heal"],
    "hole": ["whole"],
    "whole": ["hole"],
    "idle": ["idol"],
    "imminent": ["eminent"],
    "eminent": ["imminent"],
    "led": ["lead"],
    "lead": ["led"],
    "lesson": ["lessen"],
    "lessen": ["lesson"],
    "lightning": ["lightening"],
    "mail": ["male"],
    "male": ["mail"],
    "meet": ["meat"],
    "meat": ["meet"],
    "miner": ["minor"],
    "minor": ["miner"],
    "moral": ["morale"],
    "morale": ["moral"],
    "of": ["off"],
    "off": ["of"],
    "one": ["won"],
    "won": ["one"],
    "passed": ["past"],
    "past": ["passed"],
    "patience": ["patients"],
    "patients": ["patience"],
    "peace": ["piece"],
    "piece": ["peace"],
    "peak": ["peek", "pique"],
    "peek": ["peak"],
    "personal": ["personnel"],
    "personnel": ["personal"],
    "plain": ["plane"],
    "plane": ["plain"],
    "pore": ["pour"],
    "pour": ["pore"],
    "pray": ["prey"],
    "precede": ["proceed"],
    "proceed": ["precede"],
    "presence": ["presents"],
    "presents": ["presence"],
    "rain": ["reign", "rein"],
    "raise": ["rise", "raze"],
    "rise": ["raise"],
    "read": ["red"],
    "right": ["write", "rite"],
    "write": ["right"],
    "road": ["rode"],
    "sail": ["sale"],
    "sale": ["sail"],
    "scene": ["seen"],
    "seen": ["scene"],
    "seam": ["seem"],
    "seem": ["seam"],
    "sense": ["since"],
    "since": ["sense"],
    "sole": ["soul"],
    "soul": ["sole"],
    "stair": ["stare"],
    "stare": ["stair"],
    "stationary": ["stationery"],
    "stationery": ["stationary"],
    "steal": ["steel"],
    "steel": ["steal"],
    "tail": ["tale"],
    "tale": ["tail"],
    "threw": ["through"],
    "through": ["threw", "though"],
    "though": ["thought", "through"],
    "thought": ["though"],
    "waist": ["waste"],
    "waste": ["waist"],
    "wait": ["weight"],
    "weight": ["wait"],
    "weak": ["week"],
    "week": ["weak"],
    "wear": ["were", "where"],
    "were": ["where", "wear"],
    "with": ["whit"],
    "want": ["went", "wont"],
    "went": ["want"],
    "well": ["we'll", "wall"],
    "we'll": ["well"],
    "can": ["car"],
    "just": ["dust"],
    "how": ["who"],
    "who": ["how"],
    "own": ["now"],
    "not": ["note", "now"],
    "note": ["not"],
    "use": ["us"],
    "us": ["use"],
    "plan": ["plane"],
    "star": ["start"],
    "start": ["star"],
    "state": ["stat"],
    "wording": ["working"],
    "working": ["wording"],
    "build": ["built"],
    "built": ["build"],
    "live": ["life"],
    "life": ["live"],
    "code": ["core"],
    "core": ["code"],
    "data": ["date"],
    "date": ["data"],
    "test": ["text"],
    "text": ["test"],
    "file": ["fill"],
    "fill": ["file"],
    "sort": ["short"],
    "short": ["sort"],
    "send": ["sent"],
    "sent": ["send"],
    "find": ["fine"],
    "fine": ["find"],
    "mode": ["model"],
    "model": ["mode"],
    "mean": ["means"],
    "back": ["bag"],
    "time": ["item"],
    "item": ["time"],
    "most": ["must"],
    "must": ["most"],
    "still": ["till"],
    "work": ["word"],
    "cost": ["cast"],
    "cast": ["cost"],
    "path": ["part"],
    "part": ["path"],
    "user": ["used"],
    "used": ["user"],
    "ever": ["even"],
    "even": ["ever"],
    "every": ["ever"],
    "being": ["begin"],
    "begin": ["being"],
    "quite": ["quiet"],
    "adapt": ["adopt"],
    "adopt": ["adapt"],
    "alright": ["all right"],
    "apart": ["a part"],
    "everyday": ["every day"],
    "maybe": ["may be"],
    "anyway": ["any way"],
    "into": ["in to"],
    "onto": ["on to"],
    "already": ["all ready"],
    "altogether": ["all together"],
}

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Contractions (clean -> missing-apostrophe typo variants)
# ---------------------------------------------------------------------------
CONTRACTION_TYPOS: Dict[str, List[str]] = {
    "don't": ["dont"], "doesn't": ["doesnt"], "didn't": ["didnt"],
    "can't": ["cant"], "couldn't": ["couldnt"], "wouldn't": ["wouldnt"], "shouldn't": ["shouldnt"],
    "won't": ["wont"], "isn't": ["isnt"], "aren't": ["arent"], "wasn't": ["wasnt"], "weren't": ["werent"],
    "hasn't": ["hasnt"], "haven't": ["havent"], "hadn't": ["hadnt"],
    "i'm": ["im"], "i've": ["ive", "iv"], "i'd": ["id"], "i'll": ["ill"],
    "you're": ["youre"], "you've": ["youve"], "you'd": ["youd"], "you'll": ["youll"],
    "they're": ["theyre"], "they've": ["theyve"], "they'd": ["theyd"], "they'll": ["theyll"],
    "we're": ["were"], "we've": ["weve"], "he's": ["hes"], "she's": ["shes"],
    "it's": ["its"], "that's": ["thats"], "there's": ["theres"], "here's": ["heres"],
    "what's": ["whats"], "who's": ["whos"], "where's": ["wheres"], "when's": ["whens"],
    "how's": ["hows"], "let's": ["lets"],
    "could've": ["couldve"], "would've": ["wouldve"], "should've": ["shouldve"],
    "might've": ["mightve"], "must've": ["mustve"], "y'all": ["yall"],
}

# ---------------------------------------------------------------------------
# Common 2-word phrases prone to missing-space merges when typing fast
# ---------------------------------------------------------------------------
MERGEABLE_BIGRAMS: Dict[Tuple[str, str], str] = {
    ("a", "lot"): "alot",
    ("every", "time"): "everytime",
    ("in", "front"): "infront",
    ("at", "least"): "atleast",
    ("in", "fact"): "infact",
    ("as", "well"): "aswell",
    ("never", "mind"): "nevermind",
    ("thank", "you"): "thankyou",
    ("each", "other"): "eachother",
    ("in", "case"): "incase",
    ("of", "course"): "ofcourse",
    ("no", "one"): "noone",
    ("in", "the"): "inthe",
    ("of", "the"): "ofthe",
    ("to", "the"): "tothe",
    ("on", "the"): "onthe",
    ("at", "the"): "atthe",
    ("for", "the"): "forthe",
    ("and", "the"): "andthe",
    ("to", "be"): "tobe",
    ("it", "is"): "itis",
    ("do", "not"): "donot",
    ("have", "to"): "haveto",
    ("want", "to"): "wantto",
    ("going", "to"): "goingto",
    ("need", "to"): "needto",
    ("out", "of"): "outof",
    ("kind", "of"): "kindof",
    ("sort", "of"): "sortof",
    ("every", "day"): "everyday",
    ("may", "be"): "maybe",
    ("any", "more"): "anymore",
    ("in", "to"): "into",
    ("a", "part"): "apart",
}

# Protected slang, casual abbreviations, and technical terms
# ---------------------------------------------------------------------------
DEFAULT_SLANG: Set[str] = {
    "lowkey", "highkey", "idk", "tbh", "ngl", "lmao", "lmfao", "lol", "rofl",
    "gonna", "wanna", "kinda", "sorta", "gotta", "lemme", "dunno", "ain't",
    "bro", "bruh", "dude", "fam", "vibe", "vibes", "vibing", "sus", "cap",
    "fr", "imo", "imho", "fyi", "btw", "smh", "irl", "afk", "brb", "ttyl",
    "dev", "devs", "repo", "repos", "config", "configs", "plugin", "plugins",
    "app", "apps", "doc", "docs", "env", "envs", "perf", "bench", "async",
    "sync", "todo", "todos", "changelog", "readme", "workflow", "hotkey",
    "autocorrect", "autosave", "autofill", "tokenizer", "tokenizers",
    "yeet", "goated", "mid", "based", "cringe", "clutch", "hype", "chill",
    "nah", "yup", "nope", "yeah", "yea", "yep", "ok", "okay", "pls", "plz",
    "thx", "ty", "np", "gg", "wp", "op", "nerf", "buff", "noob", "meme",
}

DEFAULT_TECH_TERMS: Set[str] = {
    "pytorch", "onnx", "symspell", "modernbert", "ettin", "kv-cache",
    "llama.cpp", "jsonl", "json", "yaml", "toml", "obsidian", "notion",
    "github", "gitlab", "docker", "kubernetes", "postgres", "sqlite",
    "redis", "fastapi", "uvicorn", "cuda", "rocm", "tensorrt", "vllm",
    "triton", "huggingface", "transformers", "numpy", "scipy", "pandas",
    "polars", "pytest", "ruff", "mypy", "typescript", "javascript",
    "nextjs", "tailwindcss", "graphql", "grpc", "rest", "oauth", "jwt",
    "wasm", "webgl", "webgpu", "simd", "avx2", "avx512", "fp16", "bf16",
    "int8", "int4", "gguf", "safetensors", "lora", "qlora", "rlhf", "dpo",
    "rag", "cpu", "gpu", "npu", "vram", "ram", "ssd", "nvme", "api", "cli",
    "sdk", "ide", "gui", "tui", "llm", "slm", "nlp", "asr", "tts", "ocr",
}

# Regex patterns for automatic token protection
_URL_RE = re.compile(r"^(?:https?://|www\.)\S+$", re.IGNORECASE)
_CODE_SPAN_RE = re.compile(r"^`[^`]+`$")
_WIKILINK_RE = re.compile(r"^\[\[.+?\]\]$")
_HASHTAG_RE = re.compile(r"^#[A-Za-z0-9_-]+$")
_EMAIL_RE = re.compile(r"^[\w.+-]+@[\w-]+\.[\w.-]+$")
_FILENAME_RE = re.compile(r"^[A-Za-z0-9_.-]+\.(?:json|jsonl|py|ts|js|md|txt|yaml|yml|toml|cpp|h|rs|go|csv|onnx|gguf|pt|bin|exe|sh|ps1)$", re.IGNORECASE)
_VERSION_RE = re.compile(r"^v?\d+(?:\.\d+)+(?:-[A-Za-z0-9.]+)?$", re.IGNORECASE)
_HAS_DIGIT_RE = re.compile(r"\d")
_WORD_SPLIT_RE = re.compile(r"^([^A-Za-z']*)([A-Za-z']+)([^A-Za-z']*)$")
_TOKEN_CHUNK_RE = re.compile(r"`[^`]+`|\[\[[^\]]+\]\]|\S+")


@dataclass
class NoiseConfig:
    """Configuration for synthetic fast-typing noise injection."""

    seed: int = 42
    # Probability a word gets corrupted when sentence is NOT preserved clean
    word_noise_rate: float = 0.14
    # Probability an entire sentence is left untouched (clean preservation)
    clean_sentence_prob: float = 0.30
    # Relative weights for error types
    weight_qwerty: float = 0.30
    weight_transpose: float = 0.20
    weight_delete: float = 0.18
    weight_double: float = 0.12
    weight_phonetic: float = 0.08
    weight_real_word: float = 0.12
    weight_apostrophe: float = 0.10
    # Probability of merging an eligible adjacent 2-word phrase into 1 token (missing space)
    split_merge_prob: float = 0.25
    # Probability of applying a second edit to the same corrupted word (for 2-edit noise)
    second_edit_prob: float = 0.18
    # Conditional probability (given a 2nd edit on len >= 6) of applying a 3rd edit (3-edit mangling)
    third_edit_prob: float = 0.28
    # Probability of injecting a clustered dirty-context burst (2-3 adjacent corrupted words)
    dirty_burst_prob: float = 0.22
    # Minimum character length for non-real-word character edits
    min_word_len: int = 3
    # Protect capitalized non-sentence-initial words (proper nouns)
    protect_proper_nouns: bool = True
    protect_slang: bool = True
    protect_tech: bool = True


@dataclass
class EditPair:
    """Token-level training pair ready for autocorrect model training."""

    context_before: str
    noisy_word: str
    context_after: str
    target_word: str
    is_changed: bool
    edit_type: str  # "none" | "qwerty" | "transpose" | "delete" | "double" | "phonetic" | "real_word" | "multi"


def _match_case(original: str, mutated: str) -> str:
    if original.isupper():
        return mutated.upper()
    if original[0].isupper():
        return mutated[0].upper() + mutated[1:]
    return mutated


class NoiseGenerator:
    """Deterministic, configurable synthetic typo generator."""

    def __init__(
        self,
        config: Optional[NoiseConfig] = None,
        extra_protected: Optional[Iterable[str]] = None,
    ) -> None:
        self.config = config or NoiseConfig()
        self.rng = random.Random(self.config.seed)
        self.extra_protected: Set[str] = {
            w.lower() for w in (extra_protected or ())
        }

    def is_protected(self, raw_token: str, token_idx: int, prev_token: Optional[str]) -> bool:
        """Return True if a token should never be corrupted."""
        if not raw_token:
            return True
        if (
            _CODE_SPAN_RE.match(raw_token)
            or _WIKILINK_RE.match(raw_token)
            or _URL_RE.match(raw_token)
            or _HASHTAG_RE.match(raw_token)
            or _EMAIL_RE.match(raw_token)
            or _FILENAME_RE.match(raw_token)
            or _VERSION_RE.match(raw_token)
        ):
            return True
        if _HAS_DIGIT_RE.search(raw_token):
            return True
        if "/" in raw_token or "\\" in raw_token or "://" in raw_token or "=" in raw_token:
            return True

        m = _WORD_SPLIT_RE.match(raw_token)
        if not m:
            return True
        core = m.group(2)
        low = core.lower()

        if low in self.extra_protected:
            return True
        if self.config.protect_slang and low in DEFAULT_SLANG:
            return True
        if self.config.protect_tech and low in DEFAULT_TECH_TERMS:
            return True
        # Mixed internal caps like PyTorch, ModernBERT, fooBar
        if any(c.isupper() for c in core[1:]):
            return True
        # Proper noun heuristic: capitalized mid-sentence (not after sentence-ending punctuation)
        if self.config.protect_proper_nouns and core[0].isupper() and token_idx > 0:
            if prev_token is None or not prev_token.endswith((".", "!", "?", ":")):
                if low != "i":
                    return True
        return False

    # ------------------------------------------------------------------
    # Single-edit mutation primitives
    # ------------------------------------------------------------------
    def apply_qwerty_sub(self, word: str) -> Optional[str]:
        candidates = [
            i for i, ch in enumerate(word)
            if ch.lower() in QWERTY_NEIGHBORS
        ]
        if not candidates:
            return None
        idx = self.rng.choice(candidates)
        ch = word[idx].lower()
        neighbors = QWERTY_NEIGHBORS[ch]
        letters, weights = zip(*neighbors)
        rep = self.rng.choices(letters, weights=weights, k=1)[0]
        if word[idx].isupper():
            rep = rep.upper()
        return word[:idx] + rep + word[idx + 1:]

    def apply_transpose(self, word: str) -> Optional[str]:
        if len(word) < 2:
            return None
        candidates = [
            i for i in range(len(word) - 1)
            if word[i].isalpha() and word[i + 1].isalpha() and word[i].lower() != word[i + 1].lower()
        ]
        if not candidates:
            return None
        idx = self.rng.choice(candidates)
        chars = list(word)
        chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
        return "".join(chars)

    def apply_delete(self, word: str) -> Optional[str]:
        if len(word) < self.config.min_word_len:
            return None
        # Slightly prefer dropping non-initial letters (natural fast typing)
        indices = list(range(1, len(word))) if len(word) > 2 else list(range(len(word)))
        alpha_indices = [i for i in indices if word[i].isalpha()]
        if not alpha_indices:
            return None
        idx = self.rng.choice(alpha_indices)
        return word[:idx] + word[idx + 1:]

    def apply_double(self, word: str) -> Optional[str]:
        alpha_indices = [i for i, ch in enumerate(word) if ch.isalpha()]
        if not alpha_indices:
            return None
        idx = self.rng.choice(alpha_indices)
        return word[:idx] + word[idx] + word[idx:]

    def apply_phonetic(self, word: str) -> Optional[str]:
        low = word.lower()
        matches: List[Tuple[int, str, str]] = []
        for pat, rep in PHONETIC_RULES:
            start = low.find(pat)
            if start != -1:
                matches.append((start, pat, rep))
        if not matches:
            return None
        start, pat, rep = self.rng.choice(matches)
        mutated = low[:start] + rep + low[start + len(pat):]
        if mutated == low:
            return None
        return _match_case(word, mutated)

    def apply_real_word(self, word: str) -> Optional[str]:
        low = word.lower()
        options = REAL_WORD_CONFUSIONS.get(low)
        if not options:
            return None
        rep = self.rng.choice(options)
        if " " in rep:
            return None  # keep token-aligned for single-word edit
        return _match_case(word, rep)

    def apply_apostrophe(self, word: str) -> Optional[str]:
        low = word.lower()
        options = CONTRACTION_TYPOS.get(low)
        if not options:
            return None
        rep = self.rng.choice(options)
        if low.startswith("i'") and self.rng.random() < 0.7:
            return rep  # fast typists usually type lowercase 'im', 'ive', 'ill'
        return _match_case(word, rep)

    def _choose_edit_type(self, word: str) -> str:
        low = word.lower()
        # Contractions strongly prefer missing-apostrophe errors when selected for corruption
        if low in CONTRACTION_TYPOS and self.config.weight_apostrophe > 0:
            if self.rng.random() < 0.72:
                return "apostrophe"
        weights: Dict[str, float] = {
            "qwerty": self.config.weight_qwerty,
            "transpose": self.config.weight_transpose,
            "delete": self.config.weight_delete,
            "double": self.config.weight_double,
            "phonetic": self.config.weight_phonetic,
            "real_word": self.config.weight_real_word if low in REAL_WORD_CONFUSIONS else 0.0,
            "apostrophe": self.config.weight_apostrophe if low in CONTRACTION_TYPOS else 0.0,
        }
        names = list(weights.keys())
        probs = list(weights.values())
        if sum(probs) <= 0.0:
            return "none"
        return self.rng.choices(names, weights=probs, k=1)[0]

    def corrupt_word(self, word: str) -> Tuple[str, str]:
        """Corrupt a single alphabetic word. Returns (noisy_word, edit_type)."""
        if len(word) < 2:
            return word, "none"

        edit_type = self._choose_edit_type(word)
        if edit_type == "none":
            return word, "none"
        dispatch = {
            "qwerty": self.apply_qwerty_sub,
            "transpose": self.apply_transpose,
            "delete": self.apply_delete,
            "double": self.apply_double,
            "phonetic": self.apply_phonetic,
            "real_word": self.apply_real_word,
            "apostrophe": self.apply_apostrophe,
        }
        mutated = dispatch[edit_type](word)
        if mutated is None or mutated == word:
            # Fallback to QWERTY sub if chosen rule didn't apply
            mutated = self.apply_qwerty_sub(word)
            edit_type = "qwerty"
        if mutated is None or mutated == word:
            return word, "none"

        # Occasionally inject a second (and third) edit on longer non-real-word tokens
        if (
            edit_type not in ("real_word", "apostrophe")
            and len(mutated) >= 5
            and self.rng.random() < self.config.second_edit_prob
        ):
            second_type = self.rng.choice(["qwerty", "transpose", "delete", "double"])
            second = dispatch[second_type](mutated)
            if second and second != mutated and second != word:
                mutated = second
                edit_type = "multi"
                # 3-edit clustered mangling on longer words (e.g. 'comprosoming', 'autocorretcinn')
                if len(word) >= 6 and len(mutated) >= 5 and self.rng.random() < self.config.third_edit_prob:
                    third_type = self.rng.choice(["qwerty", "transpose", "delete", "double"])
                    third = dispatch[third_type](mutated)
                    if third and third != mutated and third != word:
                        mutated = third
                        edit_type = "multi3"

        return mutated, edit_type

    # ------------------------------------------------------------------
    # Sentence & dataset API
    # ------------------------------------------------------------------
    def corrupt_sentence(
        self,
        sentence: str,
        force_clean: Optional[bool] = None,
    ) -> Tuple[str, List[Dict[str, object]]]:
        """Corrupt a sentence, returning (noisy_sentence, edits_list).

        Respects clean_sentence_prob and preserves inline code, wikilinks,
        URLs, numbers, proper nouns, tech jargon, and casual slang.
        """
        tokens = _TOKEN_CHUNK_RE.findall(sentence)
        if not tokens:
            return sentence, []

        if force_clean is True or (
            force_clean is None and self.rng.random() < self.config.clean_sentence_prob
        ):
            return " ".join(tokens), []

        # Optional clustered dirty-context burst: pick 2-3 adjacent words to force-corrupt
        burst_indices: Set[int] = set()
        if len(tokens) >= 5 and self.rng.random() < self.config.dirty_burst_prob:
            burst_len = self.rng.choice([2, 3])
            start_i = self.rng.randint(0, len(tokens) - burst_len)
            for bi in range(start_i, start_i + burst_len):
                burst_indices.add(bi)

        noisy_tokens: List[str] = []
        edits: List[Dict[str, object]] = []
        idx = 0
        while idx < len(tokens):
            tok = tokens[idx]
            prev_tok = tokens[idx - 1] if idx > 0 else None

            # Check eligible 2-word missing-space merge (e.g. "a lot" -> "alot", "in the" -> "inthe")
            if idx + 1 < len(tokens) and self.config.split_merge_prob > 0:
                tok2 = tokens[idx + 1]
                m1 = _WORD_SPLIT_RE.match(tok)
                m2 = _WORD_SPLIT_RE.match(tok2)
                if m1 and m2 and not m1.group(3) and not m2.group(1):
                    p1, c1, _ = m1.groups()
                    _, c2, s2 = m2.groups()
                    pair_key = (c1.lower(), c2.lower())
                    merged: Optional[str] = None
                    if (
                        pair_key in MERGEABLE_BIGRAMS
                        and not self.is_protected(tok, idx, prev_tok)
                        and not self.is_protected(tok2, idx + 1, tok)
                        and self.rng.random() < self.config.split_merge_prob
                    ):
                        merged = _match_case(c1, MERGEABLE_BIGRAMS[pair_key])
                    elif (
                        not self.is_protected(tok, idx, prev_tok)
                        and not self.is_protected(tok2, idx + 1, tok)
                        and c1.isalpha() and c2.isalpha()
                        and c1.islower() and c2.islower()
                        and len(c1) >= 2 and len(c2) >= 2
                        and 5 <= len(c1) + len(c2) <= 13
                        and self.rng.random() < (self.config.split_merge_prob * 0.08)
                    ):
                        merged = c1 + c2
                    if merged:
                        noisy_tokens.append(f"{p1}{merged}{s2}")
                        edits.append(
                            {
                                "noisy": merged,
                                "clean": f"{c1} {c2}",
                                "type": "split_merge",
                                "token_idx": len(noisy_tokens) - 1,
                                "clean_span": (idx, idx + 2),
                            }
                        )
                        idx += 2
                        continue

            in_burst = idx in burst_indices
            if (
                self.is_protected(tok, idx, prev_tok)
                or (not in_burst and self.rng.random() >= self.config.word_noise_rate)
            ):
                noisy_tokens.append(tok)
                idx += 1
                continue

            m = _WORD_SPLIT_RE.match(tok)
            if not m:
                noisy_tokens.append(tok)
                idx += 1
                continue
            prefix, core, suffix = m.groups()
            if (
                len(core) < self.config.min_word_len
                and core.lower() not in REAL_WORD_CONFUSIONS
                and core.lower() not in CONTRACTION_TYPOS
            ):
                noisy_tokens.append(tok)
                idx += 1
                continue

            noisy_core, edit_type = self.corrupt_word(core)
            if edit_type == "none" or noisy_core == core:
                noisy_tokens.append(tok)
                idx += 1
                continue

            noisy_tok = f"{prefix}{noisy_core}{suffix}"
            noisy_tokens.append(noisy_tok)
            edits.append(
                {
                    "noisy": noisy_core,
                    "clean": core,
                    "type": edit_type,
                    "token_idx": len(noisy_tokens) - 1,
                    "clean_span": (idx, idx + 1),
                }
            )
            idx += 1

        return " ".join(noisy_tokens), edits

    def generate_edit_pairs(
        self,
        sentences: Sequence[str],
        context_window: int = 16,
    ) -> List[EditPair]:
        """Generate token-level training pairs from clean sentences (preserving split/merge alignment).

        Returns list of EditPair(context_before, noisy_word, context_after,
        target_word, is_changed, edit_type).
        """
        pairs: List[EditPair] = []
        for sentence in sentences:
            clean_tokens = _TOKEN_CHUNK_RE.findall(sentence)
            noisy_sent, edits = self.corrupt_sentence(sentence)
            noisy_tokens = _TOKEN_CHUNK_RE.findall(noisy_sent)
            edit_by_noisy_idx: Dict[int, Dict[str, object]] = {int(e["token_idx"]): e for e in edits}

            # Reconstruct exact clean alignment for every noisy token (handles 2-to-1 merges cleanly!)
            clean_pos = 0
            aligned_clean: List[str] = []
            aligned_ok = True
            for n_idx, n_tok in enumerate(noisy_tokens):
                ed = edit_by_noisy_idx.get(n_idx)
                if ed is not None and "clean_span" in ed:
                    c_start, c_end = ed["clean_span"]  # type: ignore[misc]
                    if c_start != clean_pos or c_end > len(clean_tokens):
                        aligned_ok = False
                        break
                    aligned_clean.append(" ".join(clean_tokens[c_start:c_end]))
                    clean_pos = c_end
                else:
                    if clean_pos >= len(clean_tokens):
                        aligned_ok = False
                        break
                    aligned_clean.append(clean_tokens[clean_pos])
                    clean_pos += 1

            if not aligned_ok or clean_pos != len(clean_tokens):
                continue

            for idx, (noisy_tok, clean_tok) in enumerate(zip(noisy_tokens, aligned_clean)):
                start = max(0, idx - context_window)
                end = min(len(noisy_tokens), idx + context_window + 1)
                ctx_before = " ".join(noisy_tokens[start:idx])
                ctx_after = " ".join(noisy_tokens[idx + 1:end])
                ed = edit_by_noisy_idx.get(idx)
                is_changed = (ed is not None) or (noisy_tok != clean_tok)
                edit_type = str(ed["type"]) if ed is not None else "none"
                pairs.append(
                    EditPair(
                        context_before=ctx_before,
                        noisy_word=noisy_tok,
                        context_after=ctx_after,
                        target_word=clean_tok,
                        is_changed=is_changed,
                        edit_type=edit_type,
                    )
                )
        return pairs


def generate_training_pairs(
    sentences: Sequence[str],
    seed: int = 42,
    word_noise_rate: float = 0.14,
    clean_sentence_prob: float = 0.30,
    context_window: int = 8,
) -> List[Tuple[str, str, str, str, bool]]:
    """Convenience function returning tuples:
    (context_before, noisy_word, context_after, target_word, is_changed).
    """
    cfg = NoiseConfig(
        seed=seed,
        word_noise_rate=word_noise_rate,
        clean_sentence_prob=clean_sentence_prob,
    )
    gen = NoiseGenerator(cfg)
    return [
        (p.context_before, p.noisy_word, p.context_after, p.target_word, p.is_changed)
        for p in gen.generate_edit_pairs(sentences, context_window=context_window)
    ]
