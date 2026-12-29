"""Multi-source clean + real human/GEC typo corpora with strict train/val isolation."""

from __future__ import annotations

import difflib
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from engine.candidates import (
    APOSTROPHE_FIXES,
    MERGED_WORD_SPLITS,
    Candidate,
    CandidateGenerator,
    phonetic_key,
    weighted_damerau_levenshtein,
)
from engine.guards import should_protect_word
from engine.noise_generator import (
    CONTRACTION_TYPOS,
    MERGEABLE_BIGRAMS,
    REAL_WORD_CONFUSIONS,
    EditPair,
    NoiseConfig,
    NoiseGenerator,
)

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
WORD_ONLY_RE = re.compile(r"^[A-Za-z][A-Za-z'-]*$")
TOKEN_RE = re.compile(r"[A-Za-z\u00C0-\u024F0-9]+(?:['\u2019-][A-Za-z\u00C0-\u024F0-9]+)*")


def _stable_bucket(text: str, mod: int = 20) -> int:
    h = hashlib.blake2b(text.strip().lower().encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little") % mod


def _is_val_text(text: str) -> bool:
    """Deterministic 5% held-out partition by sentence hash (strict zero train/val overlap)."""
    return _stable_bucket(text, 20) == 0


def _clean_sentence(s: str) -> Optional[str]:
    s = re.sub(r"\s+", " ", s).strip()
    s = s.replace(" @-@ ", "-").replace(" @.@ ", ".").replace(" @,@ ", ",")
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    words = s.split()
    if not (6 <= len(words) <= 36):
        return None
    alpha = sum(c.isalpha() for c in s)
    if alpha < len(s) * 0.70:
        return None
    return s


def _casual_contraction_sentences(rng: random.Random, count: int) -> List[str]:
    """Synthetic casual first-person / dev / student prose rich in contractions, split phrases & confusables."""
    templates = [
        "I don't think it's a lot of work to fix every time the {noun} updates automatically.",
        "Honestly I'm not sure whether we'll lose {noun} if the {adj} cache restarts right now.",
        "We can't afford to break proper names or numbers, in fact that's the main principle here.",
        "I've noticed you're typing really fast when you're taking notes during the {noun} lecture.",
        "It's quite hard to know where the {adj} bug came from without checking their logs first.",
        "There's a lot more headroom on the card than I thought, so we won't need to shrink it.",
        "She's going to review the {adj} draft every day before we send it out to the team.",
        "They're still testing whether the {noun} runs faster than before on both machines.",
        "He didn't realize it wasn't working until he checked the output file in front of everyone.",
        "If it's too quiet in the room I'll move over here so you can hear what I'm saying.",
        "At least we shouldn't have to rewrite the whole {noun} from scratch every time it changes.",
        "I couldn't tell whose {noun} was causing the effect, as well as why it happened at all.",
        "You'll want to check the right word in context, because a simple rule doesn't know meaning.",
        "I'd rather keep a clean word untouched than accidentally change a name in my notes.",
        "That's why we're measuring precision and recall separately instead of just looking at accuracy.",
        "Of course no one wants an autocorrect tool that breaks code snippets or technical terms.",
        "We've seen that phonetic mistakes are way harder to catch when you don't have bidirectional context.",
        "It doesn't take a lot of memory, and it's fast enough that you won't even feel the latency.",
        "Let's check if they've already merged the branch in case there's a conflict on main.",
        "Sometimes people press two keys in the wrong order or drop a space in the middle of a phrase.",
        "I'm pretty sure I led the review yesterday, though I'll double check the notes just in case.",
        "Take a deep breath and read the last paragraph aloud so you can hear if the wording flows.",
        "Make sure the service restarts cleanly when it's finished updating its local configuration.",
        "Could you explain the difference between a causal model and a casual note in plain English?",
        "We should separate the clean validation split from the training data so there's zero leakage.",
        "I'll definitely test that setup tonight, and we'll see whether the weather holds up tomorrow.",
        "Please accept my advice and adapt the script before you lose your unsaved edits.",
        "Every time I write a lot of notes quickly, I'm surprised how often I swap word and world.",
        "In fact, it's not even a big deal if we wait a bit longer to ensure everything is rock solid.",
        "Maybe it may be better to check everyday habits every day instead of rushing through them.",
    ]
    adjs = ["fast", "tiny", "smart", "clean", "lightweight", "accurate", "simple", "reliable", "private", "modern", "local", "stable"]
    nouns = ["model", "engine", "plugin", "script", "benchmark", "daemon", "pipeline", "encoder", "ranker", "system", "config", "notes"]
    out: List[str] = []
    for _ in range(count):
        t = rng.choice(templates)
        out.append(t.format(adj=rng.choice(adjs), noun=rng.choice(nouns)))
    return out


def _extract_c4_gec_pairs(
    max_rows: int = 45_000,
    max_pairs: int = 22_000,
    cand_gen: Optional[CandidateGenerator] = None,
) -> Tuple[List[EditPair], List[EditPair], List[str]]:
    """Extract clean single-word & split-merge real GEC typo pairs from C4-200M parquet splits."""
    from datasets import load_dataset

    train_pairs: List[EditPair] = []
    val_pairs: List[EditPair] = []
    clean_sents: List[str] = []
    seen_sents: Set[str] = set()

    for repo in ("512duncanl/c4_200m_cleaned_365k", "martinsr/c4_200m"):
        if len(train_pairs) >= max_pairs:
            break
        try:
            print(f"Streaming real GEC pairs from {repo}...", flush=True)
            ds = load_dataset(repo, split="train", streaming=True)
            for idx_row, row in enumerate(ds):
                if idx_row >= max_rows or len(train_pairs) >= max_pairs:
                    break
                inp = str(row.get("input", "")).strip()
                out = str(row.get("output", "")).strip()
                clean_s = _clean_sentence(out)
                if not clean_s or len(inp) < 20:
                    continue
                if clean_s not in seen_sents and len(clean_sents) < 30_000:
                    seen_sents.add(clean_s)
                    clean_sents.append(clean_s)

                in_toks = inp.split()
                out_toks = out.split()
                if not (6 <= len(in_toks) <= 36 and 6 <= len(out_toks) <= 36):
                    continue
                if abs(len(in_toks) - len(out_toks)) > 3:
                    continue

                sm = difflib.SequenceMatcher(None, in_toks, out_toks, autojunk=False)
                is_val = _is_val_text(clean_s)
                for tag, i1, i2, j1, j2 in sm.get_opcodes():
                    if tag != "replace":
                        continue
                    # 1-to-1 word edit (non-word typo, contraction, or close real-word confusion)
                    if (i2 - i1) == 1 and (j2 - j1) == 1:
                        nw_raw = in_toks[i1]
                        cw_raw = out_toks[j1]
                        nw = nw_raw.strip(".,;:!?\"'()[]{}")
                        cw = cw_raw.strip(".,;:!?\"'()[]{}")
                        if not nw or not cw or nw.lower() == cw.lower():
                            continue
                        if not WORD_ONLY_RE.match(nw) or not WORD_ONLY_RE.match(cw):
                            continue
                        if len(nw) < 2 or len(cw) < 2:
                            continue
                        # Filter out semantic/grammatical rewrites (keep true spelling/typo/confusion/contraction)
                        n_low, c_low = nw.lower(), cw.lower()
                        w_dist = weighted_damerau_levenshtein(n_low, c_low)
                        is_known_n = cand_gen.is_known_word(nw) if cand_gen else False
                        is_apos = (c_low.replace("'", "") == n_low) or (n_low in APOSTROPHE_FIXES and APOSTROPHE_FIXES[n_low].lower() == c_low)
                        is_conf = (
                            (c_low in REAL_WORD_CONFUSIONS.get(n_low, []))
                            or (n_low in REAL_WORD_CONFUSIONS.get(c_low, []))
                            or (cand_gen is not None and c_low in cand_gen.confusion_map.get(n_low, set()))
                        )
                        is_phon = bool(phonetic_key(n_low) and phonetic_key(n_low) == phonetic_key(c_low))

                        if is_known_n:
                            # Real-word edit: ONLY genuine autocorrect confusions or missing apostrophes!
                            # Strictly exclude singular/plural (-s/-es) and verb-tense (-d/-ed) grammar rewrites!
                            if not (is_apos or is_conf):
                                continue
                            etype = "real_word_gec"
                        else:
                            # Non-word typo: require plausible edit distance or phonetic/apostrophe match
                            if not (is_apos or is_phon or w_dist <= 2.9):
                                continue
                            if cand_gen is not None and not cand_gen.is_known_word(cw):
                                continue
                            etype = "non_word_gec"

                        ctx_b = " ".join(in_toks[max(0, i1 - 16) : i1])
                        ctx_a = " ".join(in_toks[i2 : min(len(in_toks), i2 + 16)])
                        ep = EditPair(ctx_b, nw, ctx_a, cw, True, etype)
                        (val_pairs if is_val else train_pairs).append(ep)

                    # 1-to-2 missing-space split ("alot" -> "a lot", "inthe" -> "in the")
                    elif (i2 - i1) == 1 and (j2 - j1) == 2:
                        nw = in_toks[i1].strip(".,;:!?\"'()[]{}")
                        c1 = out_toks[j1].strip(".,;:!?\"'()[]{}")
                        c2 = out_toks[j1 + 1].strip(".,;:!?\"'()[]{}")
                        if (
                            nw and c1 and c2
                            and WORD_ONLY_RE.match(nw) and WORD_ONLY_RE.match(c1) and WORD_ONLY_RE.match(c2)
                            and nw.lower() == (c1 + c2).lower()
                        ):
                            ctx_b = " ".join(in_toks[max(0, i1 - 16) : i1])
                            ctx_a = " ".join(in_toks[i2 : min(len(in_toks), i2 + 16)])
                            ep = EditPair(ctx_b, nw, ctx_a, f"{c1} {c2}", True, "split_merge_gec")
                            (val_pairs if is_val else train_pairs).append(ep)
        except Exception as e:
            print(f"Warning: {repo} stream failed ({e})", flush=True)

    print(
        f"Extracted C4-200M real GEC pairs: {len(train_pairs)} train, {len(val_pairs)} val, "
        f"{len(clean_sents)} clean sentences.",
        flush=True,
    )
    return train_pairs, val_pairs, clean_sents


def _extract_wi_locness_pairs(
    cand_gen: Optional[CandidateGenerator] = None,
) -> Tuple[List[EditPair], List[EditPair]]:
    """Extract genuine human essay typo/spelling/confusion edits from martinsr/wi_locness."""
    from datasets import load_dataset

    train_pairs: List[EditPair] = []
    val_pairs: List[EditPair] = []
    try:
        print("Streaming real human essay edits from martinsr/wi_locness...", flush=True)
        for split in ("train", "validation"):
            try:
                ds = load_dataset("martinsr/wi_locness", split=split, streaming=True)
            except Exception:
                continue
            for row in ds:
                text = row.get("text", "")
                edits = row.get("edits") or {}
                starts = edits.get("start") or []
                ends = edits.get("end") or []
                reps = edits.get("text") or []
                if not text or not starts:
                    continue
                is_val = (split == "validation") or _is_val_text(text[:120])
                for s, e, rep in zip(starts, ends, reps):
                    if rep is None:
                        continue
                    orig = text[s:e].strip()
                    rep_s = str(rep).strip()
                    if not orig or not rep_s or orig.lower() == rep_s.lower():
                        continue
                    if " " in orig:
                        continue
                    nw = orig.strip(".,;:!?\"'()[]{}")
                    cw_parts = [p.strip(".,;:!?\"'()[]{}") for p in rep_s.split()]
                    if not nw or not WORD_ONLY_RE.match(nw):
                        continue
                    if len(cw_parts) == 1:
                        cw = cw_parts[0]
                        if not cw or not WORD_ONLY_RE.match(cw) or len(nw) < 2 or len(cw) < 2:
                            continue
                        n_low, c_low = nw.lower(), cw.lower()
                        w_dist = weighted_damerau_levenshtein(n_low, c_low)
                        is_known_n = cand_gen.is_known_word(nw) if cand_gen else False
                        is_apos = (c_low.replace("'", "") == n_low) or (n_low in APOSTROPHE_FIXES and APOSTROPHE_FIXES[n_low].lower() == c_low)
                        is_conf = (
                            (c_low in REAL_WORD_CONFUSIONS.get(n_low, []))
                            or (n_low in REAL_WORD_CONFUSIONS.get(c_low, []))
                            or (cand_gen is not None and c_low in cand_gen.confusion_map.get(n_low, set()))
                        )
                        is_phon = bool(phonetic_key(n_low) and phonetic_key(n_low) == phonetic_key(c_low))
                        if is_known_n:
                            # ONLY genuine autocorrect confusions / contractions, never plural/tense grammar edits!
                            if not (is_apos or is_conf):
                                continue
                            etype = "real_word_human"
                        else:
                            if not (is_apos or is_phon or w_dist <= 2.9):
                                continue
                            if cand_gen is not None and not cand_gen.is_known_word(cw):
                                continue
                            etype = "non_word_human"
                        target_str = cw
                    elif len(cw_parts) == 2 and all(WORD_ONLY_RE.match(p) for p in cw_parts):
                        if nw.lower() != (cw_parts[0] + cw_parts[1]).lower():
                            continue
                        target_str = f"{cw_parts[0]} {cw_parts[1]}"
                        etype = "split_merge_human"
                    else:
                        continue

                    ctx_b = text[max(0, s - 380) : s].strip()
                    ctx_a = text[e : min(len(text), e + 380)].strip()
                    ep = EditPair(ctx_b, nw, ctx_a, target_str, True, etype)
                    (val_pairs if is_val else train_pairs).append(ep)
    except Exception as e:
        print(f"Warning: wi_locness stream failed ({e})", flush=True)

    print(f"Extracted WI+LOCNESS real human pairs: {len(train_pairs)} train, {len(val_pairs)} val.", flush=True)
    return train_pairs, val_pairs


def fetch_clean_sentences_v2(
    num_sentences: int = 32_000,
    seed: int = 42,
    cache_dir: Path = Path("checkpoints/data_h1"),
) -> Tuple[List[str], List[str]]:
    """Fetch diverse clean English sentences partitioned strictly into (train_sents, val_sents)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    train_cache = cache_dir / f"clean_train_{num_sentences}.txt"
    val_cache = cache_dir / f"clean_val_{num_sentences}.txt"
    if train_cache.exists() and val_cache.exists():
        tr = [l.strip() for l in train_cache.read_text(encoding="utf-8").splitlines() if l.strip()]
        va = [l.strip() for l in val_cache.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(tr) >= int(num_sentences * 0.75) and len(va) >= 300:
            print(f"Loaded cached clean sentences: {len(tr)} train, {len(va)} val from {cache_dir}.", flush=True)
            return tr, va

    rng = random.Random(seed)
    all_sents: List[str] = []
    seen: Set[str] = set()

    def _add(s: Optional[str]) -> bool:
        if not s:
            return False
        key = s.lower()
        if key in seen:
            return False
        seen.add(key)
        all_sents.append(s)
        return True

    from datasets import load_dataset

    # 1. WikiText-103 (~30%)
    target_wiki = int(num_sentences * 0.30)
    try:
        print("Streaming clean sentences from Salesforce/wikitext...", flush=True)
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
        cnt = 0
        for row in ds:
            txt = row.get("text", "").strip()
            if not txt or txt.startswith("=") or len(txt) < 40:
                continue
            for s in SENT_SPLIT_RE.split(txt):
                if _add(_clean_sentence(s)):
                    cnt += 1
                    if cnt >= target_wiki:
                        break
            if cnt >= target_wiki:
                break
        print(f"  WikiText-103: {cnt} sentences", flush=True)
    except Exception as e:
        print(f"Warning: wikitext stream failed ({e})", flush=True)

    # 2. FineWeb-Edu (~35%)
    target_fw = int(num_sentences * 0.35)
    try:
        print("Streaming clean sentences from HuggingFaceFW/fineweb-edu...", flush=True)
        ds2 = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        cnt = 0
        for row in ds2:
            txt = row.get("text", "").strip()
            if len(txt) < 60:
                continue
            for s in SENT_SPLIT_RE.split(txt[:1800]):
                if _add(_clean_sentence(s)):
                    cnt += 1
                    if cnt >= target_fw:
                        break
            if cnt >= target_fw:
                break
        print(f"  FineWeb-Edu: {cnt} sentences", flush=True)
    except Exception as e:
        print(f"Warning: fineweb-edu stream failed ({e})", flush=True)

    # 3. Synthetic-Persona-Chat (~25% - rich in casual English, contractions, conversational phrases!)
    target_chat = int(num_sentences * 0.25)
    try:
        print("Streaming conversational sentences from google/Synthetic-Persona-Chat...", flush=True)
        ds3 = load_dataset("google/Synthetic-Persona-Chat", split="train", streaming=True)
        cnt = 0
        for row in ds3:
            conv = str(row.get("Best Generated Conversation", ""))
            for line in conv.splitlines():
                line = re.sub(r"^User\s+\d+\s*:\s*", "", line).strip()
                if len(line) < 25:
                    continue
                for s in SENT_SPLIT_RE.split(line):
                    if _add(_clean_sentence(s)):
                        cnt += 1
                        if cnt >= target_chat:
                            break
                if cnt >= target_chat:
                    break
            if cnt >= target_chat:
                break
        print(f"  Persona-Chat: {cnt} sentences", flush=True)
    except Exception as e:
        print(f"Warning: Persona-Chat stream failed ({e})", flush=True)

    # 4. Casual contraction/notes templates (~10%, only in train to avoid trivial val copies)
    casual = _casual_contraction_sentences(rng, max(1200, int(num_sentences * 0.08)))

    train_sents = [s for s in all_sents if not _is_val_text(s)] + casual
    val_sents = [s for s in all_sents if _is_val_text(s)]
    rng.shuffle(train_sents)
    rng.shuffle(val_sents)

    train_cache.write_text("\n".join(train_sents), encoding="utf-8")
    val_cache.write_text("\n".join(val_sents), encoding="utf-8")
    print(f"Partitioned clean sentences: {len(train_sents)} train, {len(val_sents)} val.", flush=True)
    return train_sents, val_sents


def _convert_edit_pair_to_example(
    ep: EditPair,
    cand_gen: CandidateGenerator,
    max_candidates: int = 12,
    rng: Optional[random.Random] = None,
) -> Optional[Dict[str, Any]]:
    ctx_before = ep.context_before
    ctx_after = ep.context_after
    noisy_w = ep.noisy_word.strip(".,;:!?\"()[]{}").strip("'")
    target_w = ep.target_word.strip(".,;:!?\"()[]{}").strip("'")
    if not noisy_w or not target_w or len(noisy_w) < 2:
        return None
    if any(ch.isdigit() for ch in noisy_w):
        return None
    if not noisy_w.replace("'", "").replace("-", "").isalpha():
        return None

    is_changed = ep.is_changed and (noisy_w.lower() != target_w.lower())
    is_known, cands = cand_gen.generate(
        noisy_w,
        max_candidates=max_candidates,
        include_real_word_neighbors=True,
    )
    target_low = target_w.lower()
    target_idx = -1
    for i, c in enumerate(cands):
        if c.word == target_low:
            target_idx = i
            break

    if target_idx == -1:
        if not is_changed:
            return None
        pk_n = phonetic_key(noisy_w.lower())
        pk_t = phonetic_key(target_low) if " " not in target_low else ""
        p_match = bool(pk_n and pk_t and pk_n == pk_t)
        ch_lp, w_dist = cand_gen._channel_logp(noisy_w.lower(), target_low, is_known, p_match)
        f_lp = cand_gen._freq_logp(target_low)
        gold_cand = Candidate(
            word=target_low,
            channel_logp=ch_lp,
            freq_logp=f_lp,
            edit_dist=w_dist,
            phonetic_match=p_match,
            is_original=False,
            source="gold_injected",
        )
        if len(cands) >= max_candidates:
            cands[-1] = gold_cand
        else:
            cands.append(gold_cand)
        target_idx = len(cands) - 1

    if len(cands) < 2:
        return None

    return {
        "before": ctx_before[-380:],
        "noisy": noisy_w,
        "after": ctx_after[:380],
        "is_known": is_known,
        "is_changed": is_changed,
        "edit_type": ep.edit_type,
        "target_idx": target_idx,
        "cands": [
            (c.word, c.channel_logp, c.freq_logp, c.edit_dist, float(c.phonetic_match), float(c.is_original))
            for c in cands
        ],
    }


def build_or_load_dataset_v2(
    cand_gen: CandidateGenerator,
    num_sentences: int = 32_000,
    max_examples: int = 100_000,
    max_candidates: int = 12,
    include_real_corpora: bool = True,
    seed: int = 42,
    cache_dir: Path = Path("checkpoints/data_h1"),
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Build & cache balanced, multi-source train + val token ranking examples."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = f"v3_ex_{max_examples}_s{num_sentences}_mc{max_candidates}_real{int(include_real_corpora)}_seed{seed}"
    train_path = cache_dir / f"train_{tag}.jsonl"
    val_path = cache_dir / f"val_{tag}.jsonl"

    if train_path.exists() and val_path.exists():
        print(f"Loading cached examples from {train_path}...", flush=True)
        tr = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        va = [json.loads(l) for l in val_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"Loaded {len(tr)} train and {len(va)} val examples.", flush=True)
        return tr, va

    rng = random.Random(seed)
    train_sents, val_sents = fetch_clean_sentences_v2(
        num_sentences=num_sentences, seed=seed, cache_dir=cache_dir
    )

    real_train_pairs: List[EditPair] = []
    real_val_pairs: List[EditPair] = []
    if include_real_corpora:
        c4_tr, c4_va, c4_clean = _extract_c4_gec_pairs(
            max_rows=55_000, max_pairs=24_000, cand_gen=cand_gen
        )
        wi_tr, wi_va = _extract_wi_locness_pairs(cand_gen=cand_gen)
        real_train_pairs = c4_tr + wi_tr
        real_val_pairs = c4_va + wi_va
        # Also blend clean C4 sentences (disjoint train/val!)
        for s in c4_clean:
            if _is_val_text(s):
                val_sents.append(s)
            else:
                train_sents.append(s)

    def _build_split(
        sents: List[str],
        real_pairs: List[EditPair],
        limit: int,
        split_seed: int,
    ) -> List[Dict[str, Any]]:
        lrng = random.Random(split_seed)
        ng = NoiseGenerator(
            NoiseConfig(
                seed=split_seed,
                word_noise_rate=0.22,
                clean_sentence_prob=0.20,
                weight_qwerty=0.18,
                weight_transpose=0.12,
                weight_delete=0.10,
                weight_double=0.08,
                weight_phonetic=0.12,
                weight_real_word=0.55,
                weight_apostrophe=0.18,
                split_merge_prob=0.45,
                second_edit_prob=0.28,
                third_edit_prob=0.35,
                dirty_burst_prob=0.25,
            )
        )
        syn_pairs = ng.generate_edit_pairs(sents, context_window=18)
        lrng.shuffle(syn_pairs)
        lrng.shuffle(real_pairs)

        # Target balanced composition (Bayes-calibrated for high recall + 0.00 Broken/1k precision!):
        #   48% clean_keep (hard negatives: confusable words + plural/tense symspell_d1 neighbors)
        #   32% non_word (real human/GEC non-word typos + 1E/2E/3E/phonetic/contractions)
        #   13% real_word (pure autocorrect confusion pairs — zero plural/tense noise!)
        #    7% split_merge (real + synthetic missing-space splits)
        target_clean = int(limit * 0.48)
        target_rw = int(limit * 0.13)
        target_sm = int(limit * 0.07)
        target_nw = limit - target_clean - target_rw - target_sm

        buckets: Dict[str, List[Dict[str, Any]]] = {"clean": [], "rw": [], "sm": [], "nw": []}

        def _add_ep(ep: EditPair, allow_clean: bool = True) -> None:
            if not ep.is_changed:
                if not allow_clean or len(buckets["clean"]) >= target_clean:
                    return
                low = ep.noisy_word.strip(".,;:!?\"'()[]{}").lower()
                is_hard = (
                    (low in REAL_WORD_CONFUSIONS)
                    or (low in CONTRACTION_TYPOS)
                    or (low in cand_gen.confusion_map)
                    or low.endswith(("s", "ed", "ing"))
                )
                keep_prob = 0.80 if is_hard else 0.25
                if lrng.random() > keep_prob:
                    return
                ex = _convert_edit_pair_to_example(ep, cand_gen, max_candidates=max_candidates, rng=lrng)
                if ex is not None:
                    buckets["clean"].append(ex)
                return

            is_sm = ep.edit_type.startswith("split_merge")
            if is_sm:
                if len(buckets["sm"]) >= target_sm:
                    return
                ex = _convert_edit_pair_to_example(ep, cand_gen, max_candidates=max_candidates, rng=lrng)
                if ex is not None:
                    buckets["sm"].append(ex)
                return

            ex = _convert_edit_pair_to_example(ep, cand_gen, max_candidates=max_candidates, rng=lrng)
            if ex is None:
                return
            if ex["is_known"]:
                if len(buckets["rw"]) < target_rw:
                    buckets["rw"].append(ex)
            else:
                if len(buckets["nw"]) < target_nw:
                    buckets["nw"].append(ex)

        # 1. Real human & GEC pairs first (pure spelling/confusion/split-merge!)
        for ep in real_pairs:
            _add_ep(ep, allow_clean=False)

        # 2. Fill remaining quotas from synthetic pairs (including hard-negative clean keeps!)
        for ep in syn_pairs:
            if (
                len(buckets["clean"]) >= target_clean
                and len(buckets["rw"]) >= target_rw
                and len(buckets["sm"]) >= target_sm
                and len(buckets["nw"]) >= target_nw
            ):
                break
            _add_ep(ep, allow_clean=True)

        examples = buckets["clean"] + buckets["rw"] + buckets["sm"] + buckets["nw"]
        lrng.shuffle(examples)
        return examples

    train_ex = _build_split(train_sents, real_train_pairs, limit=max_examples, split_seed=seed)
    val_ex = _build_split(val_sents, real_val_pairs, limit=min(5000, max(2000, max_examples // 20)), split_seed=seed + 999)

    def _stats(name: str, exs: List[Dict[str, Any]]) -> None:
        from collections import Counter
        c = Counter()
        for e in exs:
            if not e["is_changed"]:
                c["clean_keep"] += 1
            elif e["edit_type"].startswith("split_merge"):
                c["split_merge"] += 1
            elif e["edit_type"] == "apostrophe":
                c["apostrophe"] += 1
            elif e["edit_type"] == "multi3":
                c["3edit"] += 1
            elif e["is_known"]:
                c["real_word"] += 1
            else:
                c["non_word"] += 1
        print(f"Built {name} ({len(exs)} examples): {dict(c)}", flush=True)

    _stats("TRAIN", train_ex)
    _stats("VAL", val_ex)

    with train_path.open("w", encoding="utf-8") as f:
        for e in train_ex:
            f.write(json.dumps(e) + "\n")
    with val_path.open("w", encoding="utf-8") as f:
        for e in val_ex:
            f.write(json.dumps(e) + "\n")

    return train_ex, val_ex


def build_or_load_val_sentence_suite(
    cache_dir: Path = Path("checkpoints/data_h1"),
    seed: int = 12345,
) -> Path:
    """Build a leak-free held-out sentence validation suite (~320 sentences) for post-hoc calibration.

    Uses ONLY the held-out validation sentences (hash % 20 == 0) + synthetic clean preservation sentences
    so ZERO sentences overlap with training data or eval_suite.jsonl!
    """
    out_path = cache_dir / "val_suite_v5.jsonl"
    if out_path.exists() and len(out_path.read_text(encoding="utf-8").splitlines()) >= 250:
        return out_path

    cand_gen = CandidateGenerator(max_symspell_dist=2)
    _, val_sents = fetch_clean_sentences_v2(num_sentences=32_000, seed=42, cache_dir=cache_dir)
    rng = random.Random(seed)
    pool = list(val_sents)
    rng.shuffle(pool)
    rows: List[Dict[str, Any]] = []
    idx = 0

    def _next_sent() -> str:
        nonlocal idx
        s = pool[idx % len(pool)]
        idx += 1
        return s

    def _is_verified_clean_prose(s: str) -> bool:
        """Ensure clean_prose validation sentences have no raw web typos or obscure non-dict words."""
        for m in TOKEN_RE.finditer(s):
            w = m.group(0)
            if cand_gen.is_known_word(w):
                continue
            prot, _ = should_protect_word(
                w,
                text_before=s[: m.start()],
                text_after=s[m.end() :],
                known_dict=cand_gen.known_words,
                protect_proper_names=True,
            )
            if not prot:
                return False
        return True

    # Pre-filter ALL validation pool sentences so noisy validation items don't contain
    # unlabeled raw web typos that distort precision/F0.5 during post-hoc margin calibration!
    clean_pool = [s for s in pool if _is_verified_clean_prose(s)]
    pool = clean_pool if len(clean_pool) >= 400 else pool
    idx = 0

    # 1. Verified clean preservation prose (100 sentences -> ~1,400 clean words to enforce Broken/1k == 0.00!)
    clean_added = 0
    while clean_added < 100 and idx < len(pool):
        s = _next_sent()
        rows.append({"id": f"val_clean_{clean_added:03d}", "category": "clean_prose", "noisy": s, "clean": s, "edits": []})
        clean_added += 1

    # 2. Clean preservation: names, tech, numbers, slang (20 synthetic held-out sentences)
    clean_special = [
        ("proper_names", "Dr. Lindholm emailed Sofia Castellano about the Zurich workshop on Tuesday."),
        ("proper_names", "We met Henrik Solberg and Priya Nair outside the Helsinki station."),
        ("proper_names", "Tomasz Kowalski reviewed the manuscript with Claire Beauchamp yesterday."),
        ("proper_names", "Prof. Watanabe thanked Nadia Benali for coordinating the seminar."),
        ("proper_names", "Yesterday Javier Morales visited Reykjavik with Astrid Bergstrom."),
        ("numbers_data", "The batch finished in 14.8ms at 3200Hz using 6.4GB of VRAM across 4 workers."),
        ("numbers_data", "Check release v2.4.1 on port 8765 with timeout=45s and retry=3."),
        ("numbers_data", "Revenue grew 18.5% in Q3 2026 to $1,420,000 across 92 accounts."),
        ("numbers_data", "Set max_length=256 and batch_size=32 for the 32.5M checkpoint."),
        ("numbers_data", "We logged 0.0042 error rate on 10,000 samples at 99.5% confidence."),
        ("tech_jargon", "Run unit tests on engine/two_tower.py after exporting safetensors to onnx."),
        ("tech_jargon", "The fastapi uvicorn daemon caches symspell results and kv-cache tensors."),
        ("tech_jargon", "Use pytorch bfloat16 with modernbert or roberta on cuda or macos."),
        ("tech_jargon", "Check git status in the worktree before pushing pyproject.toml to github."),
        ("tech_jargon", "We benchmarked quantized gguf weights against fp16 vllm kernels."),
        ("slang_casual", "Tbh that config is kinda hacky rn, gonna clean up the repo later lol."),
        ("slang_casual", "Idk bro, lowkey wanna test this plugin asap before we ship it."),
        ("slang_casual", "Fyi the dev docs look legit, thx for fixing the async workflow btw."),
        ("slang_casual", "Nah it's totally chill, lemme check the changelog and ping you on discord."),
        ("slang_casual", "Yep that patch is clutch, ngl the latency drop feels super smooth."),
    ]
    for i, (cat, s) in enumerate(clean_special):
        rows.append({"id": f"val_spec_{i:03d}", "category": cat, "noisy": s, "clean": s, "edits": []})

    # 3. Non-word 1-edit (55 sentences)
    ng1 = NoiseGenerator(NoiseConfig(seed=seed + 1, word_noise_rate=0.14, clean_sentence_prob=0.0, weight_real_word=0.0, weight_phonetic=0.0, weight_apostrophe=0.0, split_merge_prob=0.0, second_edit_prob=0.0, dirty_burst_prob=0.0))
    c1 = 0
    while c1 < 55 and idx < len(pool):
        s = _next_sent()
        noisy, eds = ng1.corrupt_sentence(s, force_clean=False)
        if 1 <= len(eds) <= 2:
            rows.append({"id": f"val_nw1_{c1:03d}", "category": "non_word_1edit", "noisy": noisy, "clean": s, "edits": [{"noisy": e["noisy"], "clean": e["clean"], "type": "non_word_1edit"} for e in eds]})
            c1 += 1

    # 4. Non-word 2-edit & 3-edit (40 sentences)
    ng2 = NoiseGenerator(NoiseConfig(seed=seed + 2, word_noise_rate=0.16, clean_sentence_prob=0.0, weight_real_word=0.0, weight_phonetic=0.0, weight_apostrophe=0.0, split_merge_prob=0.0, second_edit_prob=1.0, third_edit_prob=0.35, dirty_burst_prob=0.0))
    c2 = 0
    while c2 < 40 and idx < len(pool):
        s = _next_sent()
        noisy, eds = ng2.corrupt_sentence(s, force_clean=False)
        multi = [e for e in eds if e["type"] in ("multi", "multi3")]
        if multi and len(eds) <= 2:
            rows.append({"id": f"val_nw23_{c2:03d}", "category": "non_word_2edit", "noisy": noisy, "clean": s, "edits": [{"noisy": e["noisy"], "clean": e["clean"], "type": "non_word_3edit" if e["type"] == "multi3" else "non_word_2edit"} for e in eds]})
            c2 += 1

    # 5. Phonetic (25 sentences)
    ngp = NoiseGenerator(NoiseConfig(seed=seed + 3, word_noise_rate=0.25, clean_sentence_prob=0.0, weight_qwerty=0.0, weight_transpose=0.0, weight_delete=0.0, weight_double=0.0, weight_phonetic=1.0, weight_real_word=0.0, weight_apostrophe=0.0, split_merge_prob=0.0, second_edit_prob=0.0, dirty_burst_prob=0.0))
    cp = 0
    while cp < 25 and idx < len(pool):
        s = _next_sent()
        noisy, eds = ngp.corrupt_sentence(s, force_clean=False)
        ph = [e for e in eds if e["type"] == "phonetic"]
        if ph and len(eds) <= 2:
            rows.append({"id": f"val_pho_{cp:03d}", "category": "phonetic", "noisy": noisy, "clean": s, "edits": [{"noisy": e["noisy"], "clean": e["clean"], "type": "phonetic"} for e in eds]})
            cp += 1

    # 6. Real-word (65 sentences, diverse unique confusion pairs — cap 2 per pair so subtle
    # content-word & contraction confusions aren't drowned out by easy function-word swaps!)
    ngr = NoiseGenerator(NoiseConfig(seed=seed + 4, word_noise_rate=0.55, clean_sentence_prob=0.0, weight_qwerty=0.0, weight_transpose=0.0, weight_delete=0.0, weight_double=0.0, weight_phonetic=0.0, weight_real_word=1.0, weight_apostrophe=0.0, split_merge_prob=0.0, second_edit_prob=0.0, dirty_burst_prob=0.0))
    cr = 0
    rw_pair_counts: Dict[str, int] = {}
    rw_scan_idx = idx
    for _pass in range(2):
        while cr < 65 and rw_scan_idx < len(pool) * 2:
            s = pool[rw_scan_idx % len(pool)]
            rw_scan_idx += 1
            noisy, eds = ngr.corrupt_sentence(s, force_clean=False)
            rw = [e for e in eds if e["type"] == "real_word"]
            if len(rw) == 1 and len(eds) == 1:
                pair_k = str(rw[0]["clean"]).lower()
                # Skip ultra-trivial 2-letter function words on pass 0 so diverse content pairs fill first
                if _pass == 0 and pair_k in {"to", "of", "for", "by", "on", "in", "one", "for"}:
                    continue
                if rw_pair_counts.get(pair_k, 0) >= 2:
                    continue
                rw_pair_counts[pair_k] = rw_pair_counts.get(pair_k, 0) + 1
                rows.append({"id": f"val_rw_{cr:03d}", "category": "real_word", "noisy": noisy, "clean": s, "edits": [{"noisy": e["noisy"], "clean": e["clean"], "type": "real_word"} for e in eds]})
                cr += 1
    idx = max(idx, rw_scan_idx % len(pool))

    # 7. Split/merge & contractions (30 sentences)
    ngsm = NoiseGenerator(NoiseConfig(seed=seed + 5, word_noise_rate=0.25, clean_sentence_prob=0.0, weight_qwerty=0.0, weight_transpose=0.0, weight_delete=0.0, weight_double=0.0, weight_phonetic=0.0, weight_real_word=0.0, weight_apostrophe=1.0, split_merge_prob=0.90, second_edit_prob=0.0, dirty_burst_prob=0.0))
    csm = 0
    while csm < 30 and idx < len(pool):
        s = _next_sent()
        noisy, eds = ngsm.corrupt_sentence(s, force_clean=False)
        sm_eds = [e for e in eds if e["type"] in ("split_merge", "apostrophe")]
        if sm_eds and len(eds) == len(sm_eds) and len(eds) <= 2:
            rows.append({"id": f"val_sm_{csm:03d}", "category": "split_merge", "noisy": noisy, "clean": s, "edits": [{"noisy": e["noisy"], "clean": e["clean"], "type": "split_merge" if e["type"] == "split_merge" else "non_word_1edit"} for e in eds]})
            csm += 1

    cache_dir.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"Built held-out validation sentence suite: {len(rows)} sentences -> {out_path}", flush=True)
    return out_path
