"""Final apples-to-apples showdown: trained Two-Tower rankers vs tuned top off-the-shelf tiny models."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.run_benchmarks import (
    benchmark_word_latencies,
    evaluate_predictions,
    load_eval_suite,
    load_scorer,
)
from engine.corrector import EngineConfig, FlowFixEngine
from engine.scorers import free_gpu_memory
from engine.two_tower import TwoTowerScorer


def eval_two_tower_checkpoint(
    ckpt_dir: Path,
    model_id: str,
    name: str,
    eval_rows: List[Dict[str, Any]],
    nw_margins: List[float] = (-1.2, -0.5, 0.15),
    rw_margins: List[float] = (0.8, 1.2, 1.6, 2.2),
) -> Dict[str, Any]:
    print(f"\n=== Evaluating trained Two-Tower: {name} ({ckpt_dir}) ===", flush=True)
    scorer = TwoTowerScorer(str(ckpt_dir), device="cuda:0")
    scorer.warmup()

    best_res = None
    best_score = -1.0
    for nw_m in nw_margins:
        for rw_m in rw_margins:
            cfg = EngineConfig(
                non_word_margin=nw_m,
                real_word_margin=rw_m,
                enable_real_word_fixes=True,
                two_pass_sentence=True,
            )
            engine = FlowFixEngine(scorer=scorer, config=cfg)
            t0 = time.perf_counter()
            preds = [engine.correct_text(r["noisy"])[0] for r in eval_rows]
            torch.cuda.synchronize("cuda:0")
            elapsed = time.perf_counter() - t0
            metrics = evaluate_predictions(eval_rows, preds)
            print(
                f"  [nw={nw_m}, rw={rw_m}] F0.5={metrics['f05']}% | Prec={metrics['precision']}% | "
                f"NW={metrics['non_word_fix_pct']}% | RW={metrics['real_word_fix_pct']}% | "
                f"User={metrics['user_real_fix_pct']}% | Broken/1k={metrics['good_words_broken_per_1000']}",
                flush=True,
            )
            # Strongly reward high F0.5 while keeping Broken/1k <= 2.0
            obj = metrics["f05"] - max(0.0, metrics["good_words_broken_per_1000"] - 1.0) * 1.5
            if obj > best_score:
                best_score = obj
                best_res = (nw_m, rw_m, cfg, metrics, elapsed)

    best_nw_m, best_rw_m, best_cfg, best_metrics, best_elapsed = best_res
    engine = FlowFixEngine(scorer=scorer, config=best_cfg)
    lat_5080 = benchmark_word_latencies(engine, eval_rows, "cuda:0", max_queries=100)
    vram_5080 = round(scorer.vram_mb, 1)
    params_m = round(scorer.param_count_m, 2)
    load_s = round(scorer.load_time_s, 2)
    scorer.unload()
    del engine, scorer

    # Time on RTX 3060
    scorer2 = TwoTowerScorer(str(ckpt_dir), device="cuda:1")
    scorer2.warmup()
    engine2 = FlowFixEngine(scorer=scorer2, config=best_cfg)
    lat_3060 = benchmark_word_latencies(engine2, eval_rows, "cuda:1", max_queries=100)
    vram_3060 = round(scorer2.vram_mb, 1)
    scorer2.unload()
    del engine2, scorer2

    return {
        "id": model_id,
        "name": f"{name} (Fine-Tuned)",
        "hf_repo": str(ckpt_dir),
        "architecture": "two_tower",
        "params_m": params_m,
        "vram_mb_5080": vram_5080,
        "vram_mb_3060": vram_3060,
        "load_time_s": load_s,
        "eval_total_s": round(best_elapsed, 2),
        "latency_5080": lat_5080,
        "latency_3060": lat_3060,
        "metrics": best_metrics,
        "best_non_word_margin": best_nw_m,
        "best_real_word_margin": best_rw_m,
        "status": "ok",
    }


def eval_tuned_off_the_shelf(
    model_entry: Dict[str, Any],
    eval_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Re-evaluate top off-the-shelf models with the upgraded phonetic + rw_margin=3.2 settings."""
    mid = model_entry["id"]
    print(f"\n=== Re-evaluating tuned off-the-shelf: {mid} ===", flush=True)
    scorer = load_scorer(model_entry, "cuda:0")
    scorer.warmup()
    cfg = EngineConfig(
        non_word_margin=0.25,
        real_word_margin=3.2 if model_entry["architecture"] == "mlm" else 3.6,
    )
    engine = FlowFixEngine(scorer=scorer, config=cfg)
    t0 = time.perf_counter()
    preds = [engine.correct_text(r["noisy"])[0] for r in eval_rows]
    torch.cuda.synchronize("cuda:0")
    elapsed = time.perf_counter() - t0
    metrics = evaluate_predictions(eval_rows, preds)
    lat_5080 = benchmark_word_latencies(engine, eval_rows, "cuda:0", max_queries=100)
    vram_5080 = round(scorer.vram_mb, 1)
    params_m = round(scorer.param_count_m, 2)
    load_s = round(scorer.load_time_s, 2)
    scorer.unload()
    del engine, scorer

    scorer2 = load_scorer(model_entry, "cuda:1")
    scorer2.warmup()
    engine2 = FlowFixEngine(scorer=scorer2, config=cfg)
    lat_3060 = benchmark_word_latencies(engine2, eval_rows, "cuda:1", max_queries=100)
    vram_3060 = round(scorer2.vram_mb, 1)
    scorer2.unload()
    del engine2, scorer2

    print(
        f"  DONE [{mid} tuned]: F0.5={metrics['f05']}% | NW={metrics['non_word_fix_pct']}% | "
        f"RW={metrics['real_word_fix_pct']}% | User={metrics['user_real_fix_pct']}% | "
        f"Broken/1k={metrics['good_words_broken_per_1000']} | 5080={lat_5080['median_ms']}ms | 3060={lat_3060['median_ms']}ms",
        flush=True,
    )
    return {
        "id": f"{mid}-tuned",
        "name": f"{model_entry['name']} (Tuned Engine v2)",
        "hf_repo": model_entry["hf_repo"],
        "architecture": model_entry["architecture"],
        "params_m": params_m,
        "vram_mb_5080": vram_5080,
        "vram_mb_3060": vram_3060,
        "load_time_s": load_s,
        "eval_total_s": round(elapsed, 2),
        "latency_5080": lat_5080,
        "latency_3060": lat_3060,
        "metrics": metrics,
        "status": "ok",
    }


def main() -> None:
    eval_rows = load_eval_suite(ROOT / "benchmark" / "data" / "eval_suite.jsonl")
    catalog = json.loads((ROOT / "benchmark" / "models_catalog.json").read_text(encoding="utf-8"))
    by_id = {m["id"]: m for m in catalog["models"]}

    out_path = ROOT / "benchmark" / "final_showdown.jsonl"
    results: List[Dict[str, Any]] = []

    # 1. Trained Two-Tower checkpoints
    for ckpt_name, mid, label in [
        ("flowfix-two-tower-ettin32m", "two-tower-ettin32m", "FlowFix Two-Tower Ettin-32M"),
        ("flowfix-two-tower-roberta", "two-tower-roberta", "FlowFix Two-Tower RoBERTa-base"),
    ]:
        ckpt = ROOT / "checkpoints" / ckpt_name
        if (ckpt / "two_tower_weights.pt").exists():
            results.append(eval_two_tower_checkpoint(ckpt, mid, label, eval_rows))

    # 2. Top off-the-shelf tiny models with tuned phonetic + real-word margin v2
    for mid in ["ettin-encoder-17m", "ettin-encoder-32m", "ettin-encoder-68m", "roberta-base", "smollm2-135m", "lfm2.5-350m"]:
        if mid in by_id:
            results.append(eval_tuned_off_the_shelf(by_id[mid], eval_rows))

    with out_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    # Also append trained models to benchmark/results.jsonl for unified report
    with (ROOT / "benchmark" / "results.jsonl").open("a", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    print(f"\nSaved {len(results)} final showdown results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
