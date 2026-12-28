"""Validation script for eval_suite.jsonl and noise_generator.py."""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
EVAL_PATH = DATA_DIR / "eval_suite.jsonl"

VALID_CATEGORIES = {
    "non_word_1edit",
    "non_word_2edit",
    "non_word_3edit",
    "phonetic",
    "real_word",
    "dirty_context",
    "proper_names",
    "numbers_data",
    "tech_jargon",
    "slang_casual",
    "clean_prose",
    "split_merge",
    "user_real",
}

PRESERVATION_CATEGORIES = {
    "proper_names",
    "numbers_data",
    "tech_jargon",
    "slang_casual",
    "clean_prose",
}

REQUIRED_KEYS = {"id", "category", "noisy", "clean", "edits", "protected_terms"}


def validate_eval_suite() -> None:
    if not EVAL_PATH.exists():
        raise FileNotFoundError(f"Missing {EVAL_PATH}")

    seen_ids: set[str] = set()
    cat_counts: collections.Counter[str] = collections.Counter()
    edit_type_counts: collections.Counter[str] = collections.Counter()
    total_examples = 0
    total_edits = 0
    total_words = 0
    pure_clean_count = 0
    pure_clean_words = 0
    errors: list[str] = []

    with EVAL_PATH.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                errors.append(f"Line {line_no}: Invalid JSON ({exc})")
                continue

            missing = REQUIRED_KEYS - set(obj.keys())
            if missing:
                errors.append(f"Line {line_no} ({obj.get('id')}): Missing keys {missing}")
                continue

            eid = obj["id"]
            if eid in seen_ids:
                errors.append(f"Line {line_no}: Duplicate id '{eid}'")
            seen_ids.add(eid)

            cat = obj["category"]
            if cat not in VALID_CATEGORIES:
                errors.append(f"{eid}: Unknown category '{cat}'")

            noisy = obj["noisy"]
            clean = obj["clean"]
            edits = obj["edits"]
            protected = obj["protected_terms"]

            if not isinstance(noisy, str) or not noisy.strip():
                errors.append(f"{eid}: Empty or invalid 'noisy'")
            if not isinstance(clean, str) or not clean.strip():
                errors.append(f"{eid}: Empty or invalid 'clean'")
            if not isinstance(edits, list):
                errors.append(f"{eid}: 'edits' must be a list")
                continue
            if not isinstance(protected, list):
                errors.append(f"{eid}: 'protected_terms' must be a list")
                continue

            noisy_tokens = noisy.split()
            total_examples += 1
            cat_counts[cat] += 1
            total_words += len(noisy_tokens)

            if len(edits) == 0:
                if noisy != clean:
                    errors.append(f"{eid}: edits is empty but noisy != clean")
                pure_clean_count += 1
                pure_clean_words += len(noisy_tokens)
            else:
                if noisy == clean:
                    errors.append(f"{eid}: edits is non-empty ({len(edits)}) but noisy == clean")
                for e_idx, ed in enumerate(edits):
                    for k in ("noisy", "clean", "type", "token_idx"):
                        if k not in ed:
                            errors.append(f"{eid} edit[{e_idx}]: missing key '{k}'")
                            break
                    else:
                        t_idx = ed["token_idx"]
                        if not isinstance(t_idx, int) or t_idx < 0 or t_idx >= len(noisy_tokens):
                            errors.append(
                                f"{eid} edit[{e_idx}]: token_idx {t_idx} out of range "
                                f"(0..{len(noisy_tokens)-1})"
                            )
                        else:
                            # Verify noisy edit substring actually lives inside noisy_tokens[t_idx]
                            target_tok = noisy_tokens[t_idx]
                            if ed["noisy"] not in target_tok and ed["noisy"] not in noisy:
                                errors.append(
                                    f"{eid} edit[{e_idx}]: noisy='{ed['noisy']}' not found in "
                                    f"token[{t_idx}]='{target_tok}'"
                                )
                        edit_type_counts[ed["type"]] += 1
                        total_edits += 1

            for term in protected:
                if term not in noisy:
                    errors.append(f"{eid}: protected term '{term}' not found in noisy text")

    print("=== eval_suite.jsonl Validation ===")
    print(f"Total examples      : {total_examples}")
    print(f"Pure clean (edits=0): {pure_clean_count} ({pure_clean_words} words)")
    print(f"Total noisy words   : {total_words}")
    print(f"Total labeled edits : {total_edits}")
    print("\nCategory counts:")
    for cat in sorted(VALID_CATEGORIES):
        print(f"  {cat:<18}: {cat_counts[cat]}")
    print("\nEdit type counts:")
    for et, cnt in edit_type_counts.most_common():
        print(f"  {et:<18}: {cnt}")

    if errors:
        print(f"\nFAILED with {len(errors)} error(s):")
        for err in errors[:30]:
            print(f"  - {err}")
        sys.exit(1)

    assert total_examples >= 250, f"Expected >= 250 examples, got {total_examples}"
    assert pure_clean_count >= 80, f"Expected >= 80 pure clean examples, got {pure_clean_count}"
    print("\nPASS: eval_suite.jsonl passed all checks!")


def validate_noise_generator() -> None:
    sys.path.insert(0, str(DATA_DIR))
    import noise_generator as ng

    print("\n=== noise_generator.py Validation ===")
    assert len(ng.REAL_WORD_CONFUSIONS) >= 120, (
        f"Expected >= 120 real-word confusion pairs, got {len(ng.REAL_WORD_CONFUSIONS)}"
    )
    print(f"Real-word confusion entries: {len(ng.REAL_WORD_CONFUSIONS)}")
    print(f"Phonetic rules             : {len(ng.PHONETIC_RULES)}")
    print(f"QWERTY keys mapped         : {len(ng.QWERTY_NEIGHBORS)}")

    # Determinism check
    sample_sentences = [
        "I think this local autocorrect pipeline should work really well for fast typing notes.",
        "Matteo Rossi benchmarked PyTorch and ONNX Runtime on 16GB VRAM at 14:30 in 2026.",
        "We saw better results from the clean validation split than from the noisy training run.",
        "Lowkey idk if this config is gonna break `const x = fooBar()` inside [[Project Notes]].",
        "Check https://github.com/foo/bar for the latest benchmark report and obsidian.json settings.",
    ]

    g1 = ng.NoiseGenerator(ng.NoiseConfig(seed=123, word_noise_rate=0.35, clean_sentence_prob=0.0))
    g2 = ng.NoiseGenerator(ng.NoiseConfig(seed=123, word_noise_rate=0.35, clean_sentence_prob=0.0))

    for s in sample_sentences:
        n1, e1 = g1.corrupt_sentence(s)
        n2, e2 = g2.corrupt_sentence(s)
        assert n1 == n2 and e1 == e2, "Generator must be deterministic with the same seed!"

    # Protection check (automatic mid-sentence proper nouns + extra_protected for sentence-initial name)
    prot_sent = (
        "Yesterday Matteo Rossi ran PyTorch v2.4.1 with ONNX on 16GB at 14:30 "
        "using https://github.com/foo/bar and `const x = fooBar()` in [[Project Notes]] #machine-learning"
    )
    g_heavy = ng.NoiseGenerator(
        ng.NoiseConfig(seed=7, word_noise_rate=1.0, clean_sentence_prob=0.0)
    )
    noisy_prot, _ = g_heavy.corrupt_sentence(prot_sent)
    for must_keep in [
        "Matteo", "Rossi", "PyTorch", "v2.4.1", "ONNX", "16GB", "14:30",
        "https://github.com/foo/bar", "`const x = fooBar()`", "[[Project Notes]]", "#machine-learning",
    ]:
        assert must_keep in noisy_prot, f"Protected token broken: {must_keep} in '{noisy_prot}'"

    # Explicit extra_protected check for sentence-initial proper noun
    g_named = ng.NoiseGenerator(
        ng.NoiseConfig(seed=7, word_noise_rate=1.0, clean_sentence_prob=0.0),
        extra_protected=["Matteo"],
    )
    noisy_named, _ = g_named.corrupt_sentence("Matteo checked the logs carefully.")
    assert noisy_named.startswith("Matteo "), f"extra_protected failed: '{noisy_named}'"

    # Clean preservation probability check
    g_clean = ng.NoiseGenerator(ng.NoiseConfig(seed=99, word_noise_rate=0.5, clean_sentence_prob=1.0))
    n_clean, e_clean = g_clean.corrupt_sentence(sample_sentences[0])
    assert n_clean == sample_sentences[0] and e_clean == [], "clean_sentence_prob=1.0 must leave sentence untouched"

    # Training pair API check
    pairs = ng.generate_training_pairs(sample_sentences, seed=42, word_noise_rate=0.25, clean_sentence_prob=0.2)
    assert len(pairs) > 20, "Expected generated edit pairs"
    changed = sum(1 for p in pairs if p[4])
    print(f"Sample training pairs generated: {len(pairs)} ({changed} changed)")
    for ctx_b, n_tok, ctx_a, t_tok, is_chg in pairs:
        if is_chg:
            print(f"  Example edit: '{n_tok}' -> '{t_tok}' | before='{ctx_b}' | after='{ctx_a}'")
            break

    print("PASS: noise_generator.py passed all checks!")


if __name__ == "__main__":
    validate_eval_suite()
    validate_noise_generator()
