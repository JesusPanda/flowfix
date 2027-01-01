"""Dictionaries that take a few bytes per entry instead of a few hundred.

A Python dict of strings costs 100 to 250 bytes per entry, and the spelling indexes have over a million entries. These
keep a sorted array of 64-bit hashes in place of the strings. Two different strings sharing a hash is possible but, at
this size, far less likely than a hardware fault.
"""

from __future__ import annotations

from array import array
from bisect import bisect_left
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from symspellpy import SymSpell
from symspellpy.editdistance import EditDistance


def _to_array(typecode: str, values: np.ndarray) -> array:
    """Looking up single numbers is several times faster in an `array` than in a numpy array."""
    out = array(typecode)
    out.frombytes(values.astype(np.dtype(typecode), copy=False).tobytes())
    return out


class CompactCounts:
    """Read-only string -> count lookup."""

    def __init__(self, items: Iterable[Tuple[str, int]]) -> None:
        hashes, counts = array("q"), array("q")
        for key, count in items:
            hashes.append(hash(key))
            counts.append(count)
        keys = np.frombuffer(hashes, dtype=np.int64)
        # np.unique keeps the first of several equal keys and a dict the last, so look from the end
        unique, first = np.unique(keys[::-1], return_index=True)
        self._hashes = _to_array("q", unique)
        self._counts = _to_array("q", np.frombuffer(counts, dtype=np.int64)[::-1][first])

    def __len__(self) -> int:
        return len(self._hashes)

    def get(self, key: str, default: Optional[int] = None) -> Optional[int]:
        h = hash(key)
        i = bisect_left(self._hashes, h)
        return self._counts[i] if i < len(self._hashes) and self._hashes[i] == h else default


class _DeleteIndex:
    """What `SymSpell._deletes` is used for while looking up: shortened word -> words it can come from."""

    def __init__(self, words: List[str], hashes: array, edits_per_word: array) -> None:
        self._words = words
        keys = np.frombuffer(hashes, dtype=np.int64)
        # Stable, so the words of an entry stay in dictionary order, which decides ties between suggestions
        order = np.argsort(keys, kind="stable")
        unique, starts = np.unique(keys[order], return_index=True)
        owners = np.repeat(np.arange(len(words), dtype=np.int32), np.frombuffer(edits_per_word, dtype=np.int32))
        self._hashes = _to_array("q", unique)
        self._starts = _to_array("i", np.append(starts, len(keys)))
        self._owners = _to_array("i", owners[order])

    def __len__(self) -> int:
        return len(self._hashes)

    def _find(self, key: str) -> int:
        h = hash(key)
        i = bisect_left(self._hashes, h)
        return i if i < len(self._hashes) and self._hashes[i] == h else -1

    def __contains__(self, key: str) -> bool:
        return self._find(key) >= 0

    def __getitem__(self, key: str) -> List[str]:
        i = self._find(key)
        if i < 0:
            raise KeyError(key)
        words = self._words
        return [words[w] for w in self._owners[self._starts[i] : self._starts[i + 1]]]


class CompactSymSpell(SymSpell):
    """SymSpell over a fixed vocabulary. Same suggestions in the same order, in about a tenth of the memory."""

    def __init__(
        self,
        words: Dict[str, int],
        max_dictionary_edit_distance: int,
        prefix_length: int = 7,
        distance_comparer: Optional[EditDistance] = None,
    ) -> None:
        super().__init__(max_dictionary_edit_distance, prefix_length, distance_comparer=distance_comparer)
        self._words = words
        self._max_length = max(map(len, words), default=0)
        hashes, edits_per_word = array("q"), array("i")
        for word in words:
            edits = self._edits_prefix(word)
            hashes.extend(map(hash, edits))
            edits_per_word.append(len(edits))
        self._deletes = _DeleteIndex(list(words), hashes, edits_per_word)

    def create_dictionary_entry(self, key: str, count: int) -> bool:
        raise TypeError("the vocabulary is fixed when a CompactSymSpell is created")

    delete_dictionary_entry = create_dictionary_entry
