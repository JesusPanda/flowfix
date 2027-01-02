"""Model-independent engine tests: candidates, window logic and the generic masked-LM runner. Needs no checkpoint."""

from __future__ import annotations

import json
import random
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import updater
from engine.candidates import Candidate, CandidateGenerator, qwerty_sub_cost, weighted_damerau_levenshtein
from engine.corrector import EngineConfig, FlowFixEngine
from engine.scorers import BaseContextScorer, MaskedLMRunner, ScoreRequest

GENERATOR = CandidateGenerator()


def reference_distance(s1: str, s2: str) -> float:
    """The textbook version of `weighted_damerau_levenshtein`, for lower-case input."""
    if s1 == s2:
        return 0.0
    if abs(len(s1) - len(s2)) > 4:
        return float(abs(len(s1) - len(s2)) + 2)

    def indel(s: str, i: int) -> float:
        return 0.38 if i >= 2 and s[i - 1] == s[i - 2] else 0.90

    dp = [[0.0] * (len(s2) + 1) for _ in range(len(s1) + 1)]
    for i in range(1, len(s1) + 1):
        dp[i][0] = dp[i - 1][0] + indel(s1, i)
    for j in range(1, len(s2) + 1):
        dp[0][j] = dp[0][j - 1] + indel(s2, j)
    for i in range(1, len(s1) + 1):
        for j in range(1, len(s2) + 1):
            best = min(
                dp[i - 1][j - 1] + qwerty_sub_cost(s1[i - 1], s2[j - 1]),
                dp[i - 1][j] + indel(s1, i),
                dp[i][j - 1] + indel(s2, j),
            )
            if i >= 2 and j >= 2 and s1[i - 1] == s2[j - 2] and s1[i - 2] == s2[j - 1]:
                best = min(best, dp[i - 2][j - 2] + 0.52)
            dp[i][j] = best
    return dp[-1][-1]


def test_distance_matches_reference() -> None:
    rng = random.Random(0)
    for _ in range(20_000):
        a = "".join(rng.choices("aabcdeert'é", k=rng.randint(0, 9)))
        b = "".join(rng.choices("aabcdeert'é", k=rng.randint(0, 9)))
        assert weighted_damerau_levenshtein(a, b) == reference_distance(a, b), (a, b)


def test_candidate_cache_never_goes_stale() -> None:
    def words(typed: str) -> List[str]:
        return [c.word for c in GENERATOR.generate(typed)[1]]

    before = words("blarfing")
    before.clear()
    assert words("blarfing"), "callers must not be able to empty the cache"

    assert "zebra" not in words("quxxing")
    GENERATOR.record_personal_correction("quxxing", "zebra")
    assert "zebra" in words("quxxing")

    assert GENERATOR.generate("zettelkastn")[0] is False
    GENERATOR.set_vault_terms(["Zettelkastn"])
    assert GENERATOR.generate("zettelkastn")[0] is True
    GENERATOR.set_vault_terms([])
    assert GENERATOR.generate("zettelkastn")[0] is False


class FakeScorer(BaseContextScorer):
    """Turns "world" into "word" and "form" into "from", each only if the fix before it is already in the context."""

    is_joint_ranker = True

    def __init__(self, batching: bool) -> None:
        super().__init__("fake", "cpu")
        self.supports_batching = batching
        self.passes = 0

    def score_candidates(self, text_before, target_word, text_after, candidates) -> Dict[str, float]:
        wanted = {"teh": "the", "world": "word", "form": "from" if "word" in text_before.split() else "form"}
        return {c: 10.0 if c == wanted.get(target_word, target_word) else 0.0 for c in candidates}

    def score_requests(self, requests):
        self.passes += 1
        return super().score_requests(requests)


def test_window_batches_without_changing_the_outcome() -> None:
    def run(batching: bool, words: List[str]):
        scorer = FakeScorer(batching)
        engine = FlowFixEngine(scorer, candidates=GENERATOR)
        decisions = engine.correct_window("fix ", words, [" "] * len(words), "now")
        return [d.replacement for d in decisions], scorer.passes

    # "form" is first judged next to "world", and has to be judged again once that is fixed.
    assert run(True, ["world", "form"])[0] == run(False, ["world", "form"])[0] == ["word", "from"]
    assert run(True, ["form", "teh", "world"])[0] == run(False, ["form", "teh", "world"])[0] == ["form", "the", "word"]
    keep = ["form", "there", "then"]
    assert run(True, keep) == (keep, 1)
    assert run(False, keep) == (keep, 3)


def tiny_models():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        AutoModelForMaskedLM, BertConfig, ModernBertConfig, PreTrainedTokenizerFast, RobertaConfig,
    )

    names = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "'", "don", "t"] + [f"w{i}" for i in range(40)]
    backend = Tokenizer(models.WordLevel({w: i for i, w in enumerate(names)}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    # Left over from training in real checkpoints. The runner must not be affected by it.
    backend.enable_truncation(5)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]",
        mask_token="[MASK]",
    )
    size = dict(
        vocab_size=len(names), hidden_size=32, num_hidden_layers=3, num_attention_heads=4, intermediate_size=48,
        max_position_embeddings=300, pad_token_id=0, bos_token_id=2, eos_token_id=3, cls_token_id=2, sep_token_id=3,
    )
    for config in (BertConfig, RobertaConfig, ModernBertConfig):
        torch.manual_seed(0)
        yield config.model_type, AutoModelForMaskedLM.from_config(config(**size)).eval(), tokenizer


@torch.inference_mode()
def test_runner_matches_one_plain_pass_per_word() -> None:
    def candidate(word: str, original: bool = False) -> Candidate:
        return Candidate(word, 0.0, 0.0, 0.0, False, original, "test")

    requests = [
        ScoreRequest("w1 w2 w3 ", "w4", " w5 w6", [candidate("w4", True), candidate("don't"), candidate("w7 w8")], True),
        ScoreRequest("", "w9", "", [candidate("w9", True), candidate("w10")], False),
        ScoreRequest("w1 " * 60, "w2", " w3" * 40, [candidate("w2", True), candidate("w3 w4 w5 w6 w7")], True),
    ]
    for name, model, tokenizer in tiny_models():
        runner = MaskedLMRunner(model, tokenizer, "cpu", max_context_chars=380)
        got = runner.score(requests, unknown_original_logp=-14.0)
        runner.close()

        for i, r in enumerate(requests):
            left = tokenizer.encode(r.text_before[-380:], add_special_tokens=False)
            right = tokenizer.encode(r.text_after[:380], add_special_tokens=False)
            for k, c in enumerate(r.candidates):
                ids = tokenizer.encode(c.word, add_special_tokens=False)
                masks = len(ids) if len(ids) <= 4 else 1
                out = model(torch.tensor([[2] + left + [4] * masks + right + [3]]), output_hidden_states=True)
                at = 1 + len(left)
                logp = out.logits[0, at : at + masks].log_softmax(-1)
                if c.is_original and not r.is_known:
                    expected = -14.0
                elif len(ids) > 4:
                    expected = logp[0, ids[0]].item() - 0.6 * (len(ids) - 1)
                else:
                    expected = sum(logp[j, t].item() for j, t in enumerate(ids)) / len(ids) ** 0.65
                assert abs(got.candidate_logp[i, k].item() - expected) < 1e-4, (name, i, c.word)
                if masks == 1:
                    assert torch.allclose(got.mask_hidden[i], out.hidden_states[-1][0, at], atol=1e-4), (name, i)
        assert model(torch.tensor([[2, 4, 3]])).logits.shape[1] == 3, "the model must be left as it was found"


def random_requests(rng: random.Random, count: int) -> List[ScoreRequest]:
    def text(most: int) -> str:
        return " ".join(f"w{rng.randrange(40)}" for _ in range(rng.randint(0, most)))

    def candidates() -> List[Candidate]:
        words = ["w4"] + rng.sample(["don't", "w7 w8", "w10", "w11", "w12", "w3 w4 w5"], rng.randint(1, 6))
        return [Candidate(w, -1.0, -2.0, 1.0, False, i == 0, "test") for i, w in enumerate(words)]

    return [ScoreRequest(text(110) + " ", "w4", " " + text(30), candidates(), rng.random() < 0.5) for _ in range(count)]


@torch.inference_mode()
def test_fixed_shapes_change_no_score_and_stay_few() -> None:
    """Metal keeps something in memory for every new shape, so text of any length must map to a few of them."""
    import json
    import tempfile
    from engine.two_tower import TwoTowerRankerModel, TwoTowerScorer, save_two_tower_int8_safetensors

    rng = random.Random(0)
    batches = [random_requests(rng, rng.choice((1, 1, 1, 2, 3, 5))) for _ in range(60)]
    for name, model, tokenizer in tiny_models():
        runner = MaskedLMRunner(model, tokenizer, "cpu", max_context_chars=380)
        plain = [runner.score(b).candidate_logp for b in batches]
        runner.fixed_shapes = True
        shapes = set()
        hook = model.register_forward_pre_hook(lambda _m, _a, kw: shapes.add(tuple(kw["input_ids"].shape)), with_kwargs=True)
        for batch, want in zip(batches, plain):
            got = runner.score(batch).candidate_logp
            assert torch.allclose(got[: want.size(0), : want.size(1)], want, atol=1e-4), name
        hook.remove()
        runner.close()
        assert all(width in (32, 64, 128, 256) for _, width in shapes), shapes

    # `model` is the ModernBERT one here
    with tempfile.TemporaryDirectory() as td:
        path = Path(td)
        ranker = TwoTowerRankerModel(backbone_config=model.config, proj_dim=32)
        ranker.backbone.load_state_dict(model.state_dict())
        ranker.backbone.tie_weights()
        save_two_tower_int8_safetensors(ranker, path / "two_tower_weights.safetensors")
        tokenizer.save_pretrained(td)
        model.config.save_pretrained(td)
        (path / "ranker_config.json").write_text(json.dumps({"backbone_id": "tiny", "proj_dim": 32}), encoding="utf-8")
        scorer = TwoTowerScorer(td, device="cpu")
        plain_scores = [scorer.score_requests(b) for b in batches]
        scorer.fixed_shapes = True
        shapes = set()
        forward = scorer.model.forward_unified

        def spy(*args, **kwargs):
            shapes.add(tuple(tuple(a.shape) for a in args))
            return forward(*args, **kwargs)

        scorer.model.forward_unified = spy
        for batch, want in zip(batches, plain_scores):
            for got_row, want_row in zip(scorer.score_requests(batch), want):
                assert got_row.keys() == want_row.keys()
                assert all(abs(got_row[w] - want_row[w]) < 1e-3 for w in want_row), (got_row, want_row)
        assert len(shapes) <= 25, len(shapes)
        scorer.unload()


def test_compact_index_matches_symspell() -> None:
    from symspellpy import SymSpell, Verbosity
    from engine.compact import CompactCounts, CompactSymSpell

    rng = random.Random(0)
    # Short words from few letters, for many neighbours and many ties
    words = {"".join(rng.choices("abcd\u00e9", k=rng.randint(1, 9))): rng.randint(1, 50) for _ in range(4000)}
    for distance in (1, 2):
        reference = SymSpell(max_dictionary_edit_distance=distance, prefix_length=7)
        for w, count in words.items():
            reference.create_dictionary_entry(w, count)
        compact = CompactSymSpell(dict(words), distance)
        for _ in range(400):
            typed = "".join(rng.choices("abcd\u00e9", k=rng.randint(0, 10)))
            for verbosity in (Verbosity.ALL, Verbosity.CLOSEST, Verbosity.TOP):
                found, wanted = (
                    [(s.term, s.distance, s.count) for s in index.lookup(typed, verbosity)] for index in (compact, reference)
                )
                assert found == wanted, (typed, distance, verbosity)

    counts = CompactCounts([*words.items(), ("a", 7), ("a", 9)])
    assert all(counts.get(w) == c for w, c in words.items() if w != "a")
    assert counts.get("a") == 9 and counts.get("zzz") is None and counts.get("zzz", 3) == 3
    assert CompactCounts(()).get("a") is None


def test_extended_vocab_and_split_merge() -> None:
    # US spellings and modern words must be recognized as known words
    for word in ("favorite", "tumor", "catalog", "artifact", "cannot"):
        assert GENERATOR.is_known_word(word), f"{word!r} should be known"

    # Homophone confusion pair added in v2
    _, cands = GENERATOR.generate("allowed")
    assert "aloud" in {c.word for c in cands}

    # Generalized split for unknown run-ons
    is_known, cands = GENERATOR.generate("ofthe")
    assert not is_known
    assert "of the" in {c.word for c in cands}

    # Adjacent-token merge candidates
    found = GENERATOR.merge_candidates("to", "gether")
    assert found is not None
    both_known, mcands = found
    assert not both_known
    assert any(c.word == "together" and c.source == "merge" for c in mcands)

    # End-to-end merge pass in FlowFixEngine.correct_text
    class MergeFakeScorer(BaseContextScorer):
        is_joint_ranker = True
        def score_candidates(self, text_before, target_word, text_after, candidates):
            return {c: 10.0 if c == "together" else 0.0 for c in candidates}

    eng = FlowFixEngine(MergeFakeScorer("fake", "cpu"), candidates=GENERATOR)
    out, edits = eng.correct_text("We worked to gether today.")
    assert out == "We worked together today.", out
    assert len(edits) == 1 and edits[0]["replacement"] == "together"


def test_int8_safetensors_roundtrip_and_tie_dedup() -> None:
    import tempfile
    from transformers import ModernBertConfig
    from engine.two_tower import (
        TwoTowerRankerModel,
        load_two_tower_weights,
        save_two_tower_int8_safetensors,
    )

    cfg = ModernBertConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=128,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=3,
        cls_token_id=2,
        sep_token_id=3,
    )
    torch.manual_seed(0)
    m = TwoTowerRankerModel(backbone_config=cfg, proj_dim=64, dtype=torch.float32)
    m.backbone.init_weights()
    m.backbone.tie_weights()
    assert m.backbone.model.embeddings.tok_embeddings.weight.data_ptr() == m.backbone.decoder.weight.data_ptr()

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        mb = save_two_tower_int8_safetensors(m, td_path / "two_tower_weights.safetensors")
        assert mb > 0
        loaded = load_two_tower_weights(td_path, load_dtype=torch.float32)
        m2 = TwoTowerRankerModel(backbone_config=cfg, proj_dim=64, dtype=torch.float32)
        m2.load_state_dict(loaded, strict=True)
        m2.backbone.tie_weights()
        assert m2.backbone.model.embeddings.tok_embeddings.weight.data_ptr() == m2.backbone.decoder.weight.data_ptr()
        # Quantization error on 2D weights must be tiny (< 1% of max abs value)
        for k, v in m.state_dict().items():
            if v.is_floating_point():
                max_abs = float(v.abs().max().item()) or 1.0
                max_err = float((v - m2.state_dict()[k]).abs().max().item())
                assert max_err <= max_abs * 0.015 + 1e-5, (k, max_err, max_abs)

        # Malformed INT8 checkpoint (missing scale tensor) MUST be rejected loudly
        from safetensors import safe_open
        from safetensors.torch import save_file as sf_save

        raw = {}
        with safe_open(str(td_path / "two_tower_weights.safetensors"), framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
            for k in f.keys():
                raw[k] = f.get_tensor(k)
        bad_key = next(k for k in raw if k.endswith(".__scale__"))
        del raw[bad_key]
        bad_dir = td_path / "bad"
        bad_dir.mkdir()
        sf_save(raw, str(bad_dir / "two_tower_weights.safetensors"), metadata=meta)
        try:
            load_two_tower_weights(bad_dir, load_dtype=torch.float32)
            assert False, "expected ValueError for missing INT8 scale tensor"
        except ValueError:
            pass


def test_merge_guards_casing_and_rejections() -> None:
    class MergeAllScorer(BaseContextScorer):
        is_joint_ranker = True

        def score_candidates(self, text_before, target_word, text_after, candidates):
            return {c: 10.0 if c in ("inside", "readers", "reader") else 0.0 for c in candidates}

    eng = FlowFixEngine(MergeAllScorer("fake", "cpu"), candidates=GENERATOR)

    # Single-letter syntax guards must NEVER be bypassed (#I nside, @I nside, /I nside)
    assert eng.merge_pair("#", "I", "nside", " today") is None
    assert eng.merge_pair("@", "I", "nside", " today") is None
    assert eng.merge_pair("/", "I", "nside", " today") is None
    assert eng.merge_pair("`", "I", "nside", "`") is None

    # Sentence-initial "I nside" must preserve uppercase -> "Inside"
    dec = eng.merge_pair("", "I", "nside", " the room.")
    assert dec is not None and dec.action == "replace" and dec.replacement == "Inside", dec

    # Rejecting a secondary merge candidate ("rea derx" -> "readers") must filter it out
    eng.record_rejection("rea derx", "readers")
    dec2 = eng.merge_pair("The ", "rea", "derx", " left.")
    assert dec2 is None or dec2.replacement.lower() != "readers", dec2


def test_teacher_availability_mask_independent_of_order() -> None:
    from engine.train_two_tower import compute_distill_losses

    logits = torch.tensor([[1.0, 2.0, 0.5], [0.2, 3.0, 0.1]])
    t_scores = torch.tensor([[-1e4, -1e4, -1e4], [0.1, 4.0, 0.0]])
    mask = torch.tensor([[True, True, True], [True, True, True]])
    targets = torch.tensor([1, 1])
    valid = torch.tensor([False, True])
    kl, mm = compute_distill_losses(logits, t_scores, mask, targets, teacher_valid=valid)
    assert kl[0].item() == 0.0 and mm[0].item() == 0.0
    assert kl[1].item() > 0.0


class EagerScorer(BaseContextScorer):
    """Always prefers a replacement, so a word is only safe if it never reaches the model."""

    is_joint_ranker = True

    def score_candidates(self, text_before, target_word, text_after, candidates) -> Dict[str, float]:
        return {c: 0.0 if c == target_word.lower() else 10.0 for c in candidates}


class HesitantScorer(BaseContextScorer):
    """Leans towards keeping the typo, as real scorers do once a word has many slips in it."""

    is_joint_ranker = True

    def __init__(self, scores: Dict[str, float]) -> None:
        super().__init__("hesitant", "cpu")
        self.scores = scores

    def score_candidates(self, text_before, target_word, text_after, candidates) -> Dict[str, float]:
        return {c: -17.0 if c == target_word.lower() else self.scores.get(c, -28.0) for c in candidates}


def test_mangled_long_words() -> None:
    def fix(word: str, **scores: float) -> str:
        engine = FlowFixEngine(HesitantScorer(scores), candidates=GENERATOR)
        return engine.correct_word("there was a big ", word, " between us", mode="delayed").replacement

    assert fix("missundestedating", misunderstanding=-20.0) == "misunderstanding"
    # Three letters shorter than what was meant, which the search used to miss
    assert "unfortunately" in [c.word for c in GENERATOR.generate("unfortunly")[1]]

    # Left alone: a runner-up nearly as good, a model that is sure, a short word, another ending on a known word
    assert fix("missundestedating", misunderstanding=-20.0, misunderstandings=-22.0) == "missundestedating"
    assert fix("missundestedating", misunderstanding=-22.0) == "missundestedating"
    assert fix("resrch", research=-19.0) == "resrch"
    assert fix("cytogeneticx", cytogenetics=-19.0) == "cytogeneticx"


def test_rare_real_words_are_known_but_never_suggested() -> None:
    for word in ("storylines", "Storylines", "storyline's", "bandmates"):
        assert GENERATOR.is_known_word(word), word
    for typo in ("accidently", "dependancy", "absorbant", "incase"):
        assert not GENERATOR.is_known_word(typo), typo
    assert "storylines" not in [c.word for c in GENERATOR.generate("storylinse")[1]]


def test_italian_is_kept_from_the_english_model() -> None:
    engine = FlowFixEngine(EagerScorer("eager", "cpu"), candidates=GENERATOR)

    def type_out(text: str) -> str:
        """Each word is judged as it is finished, seeing only what came before it."""
        out = ""
        for part in re.split(r"([^\W\d_]+(?:'[^\W\d_]+)*)", text):
            out += engine.correct_word(out, part).replacement if part[:1].isalpha() else part
        return out

    clean = "Domani vado al mercato con mia sorella. Non ho ancora finito, l'ho detto anche all'inizio."
    assert type_out(clean) == clean
    assert engine.correct_text(clean) == (clean, [])
    # English words are common in Italian text
    mixed = "Domani abbiamo un meeting con il team per il nuovo software."
    assert type_out(mixed) == mixed

    # One language after the other
    italian = engine.italian
    assert italian.is_italian("We will send the report. Domani vado al ", "mercato")
    assert not italian.is_italian("Domani vado al mercato. Then I will send ", "teh")
    assert italian.is_italian("Tom ", "ha"), "a name says nothing about the language"
    # Slips in English that happen to be Italian words
    for before, slip in (("I am going ", "ti"), ("I will put it in ", "te"), ("We need more ", "tome")):
        assert not italian.is_italian(before, slip), slip

    off = FlowFixEngine(EagerScorer("eager", "cpu"), EngineConfig(italian=False), GENERATOR)
    assert off.correct_word("Domani vado al ", "mercato").action == "replace"


def test_italian_fixes() -> None:
    engine = FlowFixEngine(EagerScorer("eager", "cpu"), candidates=GENERATOR)
    before = "Domani vado al mercato con mia "

    def fix(word: str, after: str = " e poi") -> str:
        return engine.correct_word(before, word, after).replacement

    for typed, wanted in (("sorela", "sorella"), ("perche", "perch\u00e9"), ("citt\u00e1", "citt\u00e0"), ("piu", "pi\u00f9")):
        assert fix(typed) == wanted, (typed, fix(typed))
    assert engine.correct_word(before, "sorela").reason == "non_word:italian"
    # An accent typed as an apostrophe, a brand after an elision, and chat spellings
    assert fix("perche", "' ") == "perche" and fix("dell'IKEA") == "dell'IKEA" and fix("raga") == "raga"

    engine.record_rejection("sorela", "sorella", "non_word")
    assert fix("sorela") == "sorela"


def test_chrome_update_reaches_the_folder_chrome_uses() -> None:
    def extension(folder: Path, version: str, key: str = "K") -> Path:
        folder.mkdir(parents=True)
        (folder / "manifest.json").write_text(json.dumps({"key": key, "version": version}), encoding="utf-8")
        (folder / "background.js").write_text(version, encoding="utf-8")
        return folder

    def profile(name: str, file: str, path: str) -> None:
        (chrome / name).mkdir(parents=True)
        entry = {"extensions": {"settings": {updater.CHROME_EXTENSION_ID: {"path": path}}}}
        (chrome / name / file).write_text(json.dumps(entry), encoding="utf-8")

    with tempfile.TemporaryDirectory() as tmp:
        root, chrome = Path(tmp), Path(tmp) / "Chrome"
        used, other = extension(root / "Unzipped here", "0.1.0"), extension(root / "other", "0.1.0", key="X")
        (used / "notes.txt").write_text("mine", encoding="utf-8")
        profile("Default", "Secure Preferences", str(used))
        profile("Profile 1", "Preferences", str(other))  # Some other extension
        profile("Profile 2", "Preferences", "relative/1.0_0")
        profile("Profile 3", "Preferences", str(root / "gone"))
        (chrome / "Broken").mkdir()
        (chrome / "Broken" / "Preferences").write_text("{", encoding="utf-8")
        assert updater.find_loaded_extension_dirs("K", [chrome, root / "no browser"]) == [used]

        bundle = extension(root / "new", "0.1.1")
        shutil.make_archive(str(root / "bundle"), "zip", bundle)
        manager = updater.UpdateManager(root_dir=root / "daemon")
        manager._cached_releases, manager._cached_at = [{"tag_name": "v0.1.1"}], time.time()
        saved = updater._browser_data_dirs, updater._download_release_asset
        updater._browser_data_dirs = lambda: [chrome]
        updater._download_release_asset = lambda repo, tag, name, dst: shutil.copyfile(root / "bundle.zip", dst)
        try:
            reply = manager.install_chrome_ui_bundle()
            assert (reply["version"], reply["dist_dir"]) == ("0.1.1", str(used))
            assert (used / "background.js").read_text(encoding="utf-8") == "0.1.1"
            assert sorted(f.name for f in used.iterdir()) == ["background.js", "manifest.json", "notes.txt"]
            assert (other / "background.js").read_text(encoding="utf-8") == "0.1.0"
            assert not (root / "daemon").exists()

            # Chrome does not have it: the daemon's own folder, as a place to load it from
            updater._browser_data_dirs = lambda: []
            assert manager.install_chrome_ui_bundle()["dist_dir"] == str(root / "daemon" / "chrome-extension" / "dist")
        finally:
            updater._browser_data_dirs, updater._download_release_asset = saved


if __name__ == "__main__":
    for test_name, test in list(globals().items()):
        if test_name.startswith("test_"):
            test()
            print(f"[PASS] {test_name}")
