"""Comprehensive multi-GPU benchmark harness for FlowFix tiny models (RTX 5080 & RTX 3060)."""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

# Ensure repo root is importable
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.corrector import EngineConfig, FlowFixEngine
from engine.scorers import BaseContextScorer, CausalLMScorer, MLMScorer, Seq2SeqScorer, free_gpu_memory

WORD_RE = re.compile(r"[A-Za-z\u00C0-\u024F0-9]+(?:['\u2019-][A-Za-z\u00C0-\u024F0-9]+)*")


def load_eval_suite(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def word_tokens(s: str) -> List[str]:
    return WORD_RE.findall(s)


def evaluate_predictions(
    eval_rows: List[Dict[str, Any]],
    predictions: List[str],
) -> Dict[str, Any]:
    """Compute strict, honest autocorrect metrics including good-words-broken per 1,000."""
    # Track edit-level recall by category and overall precision/F0.5
    tp = 0
    fp = 0
    fn = 0

    clean_total_words = 0
    clean_broken_words = 0
    clean_broken_by_cat: Dict[str, Tuple[int, int]] = defaultdict(lambda: (0, 0))

    edit_hits_by_type: Dict[str, int] = defaultdict(int)
    edit_total_by_type: Dict[str, int] = defaultdict(int)

    cat_exact_match: Dict[str, List[int]] = defaultdict(list)
    user_real_hits = 0
    user_real_total = 0

    sample_errors: List[Dict[str, str]] = []

    for row, pred in zip(eval_rows, predictions):
        cat = row["category"]
        noisy = row["noisy"]
        clean = row["clean"]
        edits = row.get("edits", [])

        exact = int(pred.strip() == clean.strip())
        cat_exact_match[cat].append(exact)

        noisy_toks = word_tokens(noisy)
        clean_toks = word_tokens(clean)
        pred_toks = word_tokens(pred)

        # Pure clean / preservation examples (edits == [])
        if not edits:
            n_w = len(clean_toks)
            clean_total_words += n_w
            # Count how many clean words were altered
            broken = 0
            # Align by multiset/position conservatively
            for a, b in zip(clean_toks, pred_toks):
                if a != b:
                    broken += 1
            broken += abs(len(clean_toks) - len(pred_toks))
            clean_broken_words += broken
            fp += broken
            prev_b, prev_t = clean_broken_by_cat[cat]
            clean_broken_by_cat[cat] = (prev_b + broken, prev_t + n_w)
            if broken > 0 and len(sample_errors) < 12:
                sample_errors.append({"id": row["id"], "cat": cat, "noisy": noisy, "clean": clean, "pred": pred})
            continue

        # Examples WITH expected edits: evaluate each labeled edit + check untouched words!
        # Count occurrences of expected clean tokens vs noisy tokens in prediction
        pred_lower = [t.lower() for t in pred_toks]
        noisy_lower = [t.lower() for t in noisy_toks]
        clean_lower = [t.lower() for t in clean_toks]

        for ed in edits:
            etype = ed.get("type", cat)
            edit_total_by_type[etype] += 1
            if cat == "user_real":
                user_real_total += 1

            exp_clean = ed["clean"].lower()
            exp_noisy = ed["noisy"].lower()
            # Check if expected clean phrase/word appears in pred where noisy was (or net count increased)
            exp_clean_parts = word_tokens(exp_clean)
            if len(exp_clean_parts) == 1:
                hit = (
                    pred_lower.count(exp_clean_parts[0]) >= clean_lower.count(exp_clean_parts[0])
                    and pred_lower.count(exp_noisy) < noisy_lower.count(exp_noisy)
                )
            else:
                # Split/merge phrase check
                hit = exp_clean in pred.lower() and exp_noisy not in pred.lower()

            if hit:
                tp += 1
                edit_hits_by_type[etype] += 1
                if cat == "user_real":
                    user_real_hits += 1
            else:
                fn += 1
                if len(sample_errors) < 12:
                    sample_errors.append({"id": row["id"], "cat": cat, "noisy": noisy, "clean": clean, "pred": pred})

        # Also count unintended modifications to valid words inside noisy sentences
        # (any word present in BOTH noisy and clean that vanished in pred)
        expected_noisy_set = {ed["noisy"].lower() for ed in edits}
        for w in set(noisy_lower):
            if w in expected_noisy_set:
                continue
            orig_cnt = noisy_lower.count(w)
            clean_cnt = clean_lower.count(w)
            if orig_cnt == clean_cnt:
                pred_cnt = pred_lower.count(w)
                if pred_cnt < clean_cnt:
                    fp += (clean_cnt - pred_cnt)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    beta2 = 0.25  # F0.5 weights precision 2x over recall
    f05 = (1 + beta2) * precision * recall / (beta2 * precision + recall) if (precision + recall) > 0 else 0.0

    non_word_types = ["non_word_1edit", "non_word_2edit", "non_word_3edit", "phonetic", "split_merge"]
    nw_hits = sum(edit_hits_by_type[t] for t in non_word_types)
    nw_tot = sum(edit_total_by_type[t] for t in non_word_types)

    rw_hits = edit_hits_by_type["real_word"]
    rw_tot = edit_total_by_type["real_word"]

    good_broken_per_1000 = (clean_broken_words / clean_total_words * 1000.0) if clean_total_words > 0 else 0.0

    return {
        "precision": round(precision * 100, 2),
        "recall": round(recall * 100, 2),
        "f05": round(f05 * 100, 2),
        "non_word_fix_pct": round((nw_hits / nw_tot * 100) if nw_tot else 0.0, 2),
        "real_word_fix_pct": round((rw_hits / rw_tot * 100) if rw_tot else 0.0, 2),
        "user_real_fix_pct": round((user_real_hits / user_real_total * 100) if user_real_total else 0.0, 2),
        "good_words_broken_per_1000": round(good_broken_per_1000, 2),
        "clean_broken_count": clean_broken_words,
        "clean_total_words": clean_total_words,
        "clean_broken_by_cat": {k: {"broken": v[0], "total": v[1]} for k, v in clean_broken_by_cat.items()},
        "edit_recall_by_type": {
            k: round(edit_hits_by_type[k] / edit_total_by_type[k] * 100, 1)
            for k in sorted(edit_total_by_type.keys())
        },
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "sample_errors": sample_errors[:8],
    }


def load_scorer(model_entry: Dict[str, Any], device: str) -> BaseContextScorer:
    arch = model_entry["architecture"]
    repo = model_entry["hf_repo"]
    trc = bool(model_entry.get("requires_trust_remote_code", False))

    if arch == "mlm":
        return MLMScorer(repo, device=device, trust_remote_code=trc)
    if arch == "causal":
        return CausalLMScorer(repo, device=device, trust_remote_code=trc)
    if arch == "seq2seq":
        prefix = ""
        if "spoken-typo" in repo or "grammar" in repo:
            prefix = "grammar: "
        return Seq2SeqScorer(repo, device=device, prompt_prefix=prefix, trust_remote_code=trc)
    raise ValueError(f"Unknown architecture: {arch}")


def benchmark_word_latencies(
    engine: FlowFixEngine,
    eval_rows: List[Dict[str, Any]],
    device: str,
    max_queries: int = 120,
) -> Dict[str, float]:
    """Measure true per-word neural scoring latency (median & p95 ms) on a specific device."""
    latencies: List[float] = []
    # Pick realistic queries: mix of non-words & real-word checks
    queries: List[Tuple[str, str, str, str]] = []
    for row in eval_rows:
        noisy = row["noisy"]
        for ed in row.get("edits", []):
            w = ed["noisy"]
            m = re.search(rf"\b{re.escape(w)}\b", noisy)
            if m:
                queries.append((noisy[: m.start()], m.group(0), noisy[m.end() :], "delayed"))
        if len(queries) >= max_queries:
            break

    # Warmup
    for before, w, after, mode in queries[:5]:
        engine.correct_word(before, w, after, mode=mode)
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)

    for before, w, after, mode in queries[:max_queries]:
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        engine.correct_word(before, w, after, mode=mode)
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    latencies.sort()
    p50 = statistics.median(latencies) if latencies else 0.0
    p95 = latencies[int(len(latencies) * 0.95)] if latencies else 0.0
    p99 = latencies[int(len(latencies) * 0.99)] if latencies else 0.0
    return {
        "median_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "p99_ms": round(p99, 2),
        "queries": len(latencies),
    }


def run_single_model(
    model_entry: Optional[Dict[str, Any]],
    eval_rows: List[Dict[str, Any]],
    primary_device: str,
    secondary_device: Optional[str],
    eval_seq2seq_direct: bool = False,
) -> Dict[str, Any]:
    if model_entry is None:
        # Pure SymSpell + Keyboard + Phonetics baseline (no neural model)
        cfg = EngineConfig(context_weight=0.0, enable_real_word_fixes=False)
        engine = FlowFixEngine(scorer=None, config=cfg)
        t0 = time.perf_counter()
        preds = [engine.correct_text(r["noisy"])[0] for r in eval_rows]
        elapsed_s = time.perf_counter() - t0
        metrics = evaluate_predictions(eval_rows, preds)
        lat = benchmark_word_latencies(engine, eval_rows, "cpu", max_queries=120)
        return {
            "id": "baseline-symspell-phonetic",
            "name": "Baseline (SymSpell + QWERTY + Metaphone, No Neural)",
            "hf_repo": "none",
            "architecture": "heuristic",
            "params_m": 0.0,
            "vram_mb_5080": 0.0,
            "vram_mb_3060": 0.0,
            "load_time_s": 0.3,
            "eval_total_s": round(elapsed_s, 2),
            "latency_5080": lat,
            "latency_3060": lat,
            "metrics": metrics,
            "status": "ok",
        }

    mid = model_entry["id"]
    print(f"\n=== [{mid}] Loading {model_entry['hf_repo']} ({model_entry['architecture']}, {model_entry['params_m']}M) on {primary_device} ===", flush=True)
    scorer = load_scorer(model_entry, primary_device)
    scorer.warmup()

    # Tune margin slightly by architecture (Causal scores include right lookahead tokens)
    if model_entry["architecture"] == "causal":
        cfg = EngineConfig(
            channel_weight=1.0,
            context_weight=1.0,
            freq_weight=0.10,
            non_word_margin=0.25,
            real_word_margin=4.8,
        )
    elif model_entry["architecture"] == "seq2seq":
        cfg = EngineConfig(
            channel_weight=1.0,
            context_weight=0.65,
            freq_weight=0.10,
            non_word_margin=0.25,
            real_word_margin=5.0,
        )
    else:  # mlm
        cfg = EngineConfig(
            channel_weight=1.0,
            context_weight=1.0,
            freq_weight=0.12,
            non_word_margin=0.25,
            real_word_margin=4.6,
        )

    engine = FlowFixEngine(scorer=scorer, config=cfg)

    # Full accuracy evaluation on primary GPU (RTX 5080)
    t0 = time.perf_counter()
    preds: List[str] = []
    if eval_seq2seq_direct and isinstance(scorer, Seq2SeqScorer):
        for r in eval_rows:
            preds.append(scorer.generate_sentence(r["noisy"]))
    else:
        for r in eval_rows:
            fixed, _ = engine.correct_text(r["noisy"])
            preds.append(fixed)
    if primary_device.startswith("cuda"):
        torch.cuda.synchronize(primary_device)
    eval_total_s = time.perf_counter() - t0

    metrics = evaluate_predictions(eval_rows, preds)
    lat_5080 = benchmark_word_latencies(engine, eval_rows, primary_device, max_queries=100)
    vram_5080 = round(scorer.vram_mb, 1)
    params_m = round(scorer.param_count_m, 2)
    load_s = round(scorer.load_time_s, 2)

    scorer.unload()
    del engine, scorer

    # Secondary GPU timing (RTX 3060)
    lat_3060: Dict[str, float] = {}
    vram_3060 = 0.0
    if secondary_device:
        print(f"    -> Timing {mid} on {secondary_device} (RTX 3060)...", flush=True)
        scorer2 = load_scorer(model_entry, secondary_device)
        scorer2.warmup()
        engine2 = FlowFixEngine(scorer=scorer2, config=cfg)
        lat_3060 = benchmark_word_latencies(engine2, eval_rows, secondary_device, max_queries=100)
        vram_3060 = round(scorer2.vram_mb, 1)
        scorer2.unload()
        del engine2, scorer2

    res = {
        "id": mid,
        "name": model_entry["name"],
        "hf_repo": model_entry["hf_repo"],
        "architecture": model_entry["architecture"],
        "params_m": params_m,
        "vram_mb_5080": vram_5080,
        "vram_mb_3060": vram_3060,
        "load_time_s": load_s,
        "eval_total_s": round(eval_total_s, 2),
        "latency_5080": lat_5080,
        "latency_3060": lat_3060,
        "metrics": metrics,
        "status": "ok",
    }
    print(
        f"    DONE [{mid}]: F0.5={metrics['f05']}% | NW={metrics['non_word_fix_pct']}% | "
        f"RW={metrics['real_word_fix_pct']}% | User={metrics['user_real_fix_pct']}% | "
        f"Broken/1k={metrics['good_words_broken_per_1000']} | "
        f"5080={lat_5080.get('median_ms')}ms | 3060={lat_3060.get('median_ms')}ms | VRAM={vram_5080}MB",
        flush=True,
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", default=str(ROOT / "benchmark" / "models_catalog.json"))
    parser.add_argument("--eval-data", default=str(ROOT / "benchmark" / "data" / "eval_suite.jsonl"))
    parser.add_argument("--output", default=str(ROOT / "benchmark" / "results.jsonl"))
    parser.add_argument("--tiers", nargs="+", default=["tier1_must_test", "tier2_nice_to_test"])
    parser.add_argument("--only-ids", nargs="*", default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--primary-device", default="cuda:0")
    parser.add_argument("--secondary-device", default="cuda:1")
    args = parser.parse_args()

    eval_rows = load_eval_suite(Path(args.eval_data))
    catalog = json.loads(Path(args.catalog).read_text(encoding="utf-8"))
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids = set()
    if args.skip_existing and out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rec = json.loads(line)
                    if rec.get("status") == "ok":
                        done_ids.add(rec["id"])
                except Exception:
                    pass

    has_hf_token = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    sec_dev = args.secondary_device if (torch.cuda.device_count() > 1 and args.secondary_device != "none") else None

    # 1. Always run heuristic baseline first
    if "baseline-symspell-phonetic" not in done_ids and (not args.only_ids or "baseline-symspell-phonetic" in args.only_ids):
        res = run_single_model(None, eval_rows, args.primary_device, None)
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")

    # 2. Run catalog models
    skip_ids = {"byt5-text-correction", "byt5-small"}  # byt5-text-correction is punctuation-only; byt5-small is untuned base
    for m in catalog["models"]:
        mid = m["id"]
        if args.only_ids and mid not in args.only_ids:
            continue
        if not args.only_ids and m.get("priority") not in args.tiers:
            continue
        if mid in skip_ids and not args.only_ids:
            continue
        if mid in done_ids:
            print(f"Skipping already completed: {mid}", flush=True)
            continue
        if m.get("gated") and not has_hf_token:
            print(f"Skipping gated model (no HF_TOKEN): {mid}", flush=True)
            continue

        try:
            res = run_single_model(m, eval_rows, args.primary_device, sec_dev)
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(res) + "\n")
        except Exception as e:
            err_rec = {
                "id": mid,
                "name": m["name"],
                "hf_repo": m["hf_repo"],
                "architecture": m["architecture"],
                "params_m": m["params_m"],
                "status": "error",
                "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc()[-1000:],
            }
            print(f"ERROR on [{mid}]: {e}", flush=True)
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(err_rec) + "\n")
            free_gpu_memory(args.primary_device)
            if sec_dev:
                free_gpu_memory(sec_dev)


if __name__ == "__main__":
    main()
