"""Show what the daemon's memory goes to, step by step, and how fast corrections are. Leaves a running daemon alone.

    python scripts/profile-memory.py [--device auto|mps|cpu|cuda:0] [--tier small|medium|large]
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TEXT = (
    "the meeting about our new project went really well and I think everyone should read the document before we start "
    "writing code because there are many small details that matter when people work together on something important"
).split()
TYPED = ["wringly", "reasehrh", "world", "thing", "form", "basicaly", "projct", "here"]


def footprint_mb() -> float:
    """What Activity Monitor calls Memory on macOS, which includes the GPU's share. Elsewhere, memory unique to us."""
    if sys.platform == "darwin":
        info = (ctypes.c_uint64 * 64)()
        ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 4, ctypes.byref(info))
        return info[9] / 2**20  # ri_phys_footprint
    import psutil

    return psutil.Process().memory_full_info().uss / 2**20


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tier", default="medium", choices=["small", "medium", "large"])
    parser.add_argument("--corrections", type=int, default=1000)
    args = parser.parse_args()
    last = 0.0

    def report(step: str) -> None:
        nonlocal last
        gc.collect()
        now = footprint_mb()
        print(f"{step:28s}{now:7.0f} MB  ({now - last:+.0f})", flush=True)
        last = now

    report("python")
    from engine.candidates import CandidateGenerator

    candidates = CandidateGenerator()
    candidates.italian
    report("dictionaries")
    from engine.corrector import FlowFixEngine
    from engine.daemon import resolve_device
    from engine.model_manager import resolve_tier_runtime
    from engine.scorers import MLMScorer
    from engine.two_tower import TwoTowerScorer

    report("libraries")
    device = resolve_device(args.device)
    model_id, architecture = resolve_tier_runtime(args.tier)
    scorer = (TwoTowerScorer if architecture == "two_tower" else MLMScorer)(model_id, device=device)
    report(f"{args.tier} model on {device}")
    scorer.warmup()
    report("warm-up")

    engine = FlowFixEngine(scorer, candidates=candidates)
    rng = random.Random(0)
    times = []
    for i in range(1, args.corrections + 1):
        before = " ".join(rng.choices(TEXT, k=rng.randint(0, 70))) + " "
        after = " " + " ".join(rng.choices(TEXT, k=rng.randint(0, 5)))
        start = time.perf_counter()
        engine.correct_word(before, rng.choice(TYPED), after, mode="delayed")
        times.append((time.perf_counter() - start) * 1000)
        if i in (args.corrections // 10, args.corrections):
            report(f"{i} corrections")
    times.sort()
    print(f"per word: {times[len(times) // 2]:.1f} ms typical, {times[int(len(times) * 0.95)]:.1f} ms at the 95th percentile")


if __name__ == "__main__":
    main()
