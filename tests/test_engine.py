"""Model-independent engine tests: candidates, window logic and the generic masked-LM runner. Needs no checkpoint."""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Dict, List

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.candidates import Candidate, CandidateGenerator, qwerty_sub_cost, weighted_damerau_levenshtein
from engine.corrector import FlowFixEngine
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


if __name__ == "__main__":
    for test_name, test in list(globals().items()):
        if test_name.startswith("test_"):
            test()
            print(f"[PASS] {test_name}")
