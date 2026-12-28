"""Generate clean Markdown leaderboard & JSON summary from benchmark/results.jsonl."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent


def load_results(path: Path) -> List[Dict[str, Any]]:
    by_id: Dict[str, Dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        # Latest entry per id wins
        by_id[rec["id"]] = rec
    return list(by_id.values())


def generate_report(results_path: Path, out_md: Path) -> None:
    rows = load_results(results_path)
    ok_rows = [r for r in rows if r.get("status") == "ok"]
    err_rows = [r for r in rows if r.get("status") != "ok"]

    # Sort primarily by F0.5 descending, secondarily by lower Broken/1k and lower 5080 latency
    ok_rows.sort(
        key=lambda r: (
            r["metrics"]["f05"],
            -r["metrics"]["good_words_broken_per_1000"],
            -(r.get("latency_5080", {}).get("median_ms", 999.0)),
        ),
        reverse=True,
    )

    lines: List[str] = [
        "# FlowFix Multi-GPU Tiny Model Benchmark Report",
        "",
        "Evaluated on `benchmark/data/eval_suite.jsonl` (**285 examples**: 279 labeled edits across 1/2/3-edit typos, phonetic slips, real-word context errors, clustered dirty context, split/merge, and the user's real typing style + **100 clean preservation examples / 1,033 clean words** covering proper names, numbers/dates, tech jargon, slang, and prose).",
        "",
        "- **Primary GPU:** NVIDIA GeForce RTX 5080 (16 GB, CUDA 12.8 / PyTorch 2.11)",
        "- **Secondary GPU:** NVIDIA GeForce RTX 3060 (12 GB, CUDA 12.8 / PyTorch 2.11)",
        "- **Key metric:** `F0.5` (weights precision 2x over recall) and `Broken/1k` (good words wrongly altered per 1,000 clean words — lower is strictly better).",
        "",
        "## Leaderboard (Sorted by F0.5)",
        "",
        "| Rank | Model | Arch | Params | VRAM (MB) | F0.5 | Prec | Non-Word | Real-Word | User Real | Broken / 1k | 5080 p50 (p95) | 3060 p50 (p95) |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for rank, r in enumerate(ok_rows, 1):
        m = r["metrics"]
        l5 = r.get("latency_5080", {})
        l3 = r.get("latency_3060", {})
        l5_str = f"{l5.get('median_ms', 0):.1f}ms ({l5.get('p95_ms', 0):.1f})"
        l3_str = f"{l3.get('median_ms', 0):.1f}ms ({l3.get('p95_ms', 0):.1f})" if l3 else "—"
        lines.append(
            f"| {rank} | **{r['name']}** (`{r['id']}`) | `{r['architecture']}` | "
            f"{r['params_m']:.1f}M | {r['vram_mb_5080']:.0f} | **{m['f05']:.2f}%** | "
            f"{m['precision']:.1f}% | {m['non_word_fix_pct']:.1f}% | {m['real_word_fix_pct']:.1f}% | "
            f"{m['user_real_fix_pct']:.1f}% | **{m['good_words_broken_per_1000']:.2f}** | "
            f"{l5_str} | {l3_str} |"
        )

    lines.extend([
        "",
        "## Edit Recall Breakdown (Top 10 Models)",
        "",
        "| Model | 1-Edit | 2-Edit | 3-Edit | Phonetic | Real-Word | Split/Merge | Broken: Names / Num / Tech / Slang / Prose |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for r in ok_rows[:10]:
        m = r["metrics"]
        er = m.get("edit_recall_by_type", {})
        cb = m.get("clean_broken_by_cat", {})
        b_str = " / ".join(
            str(cb.get(k, {}).get("broken", 0))
            for k in ["proper_names", "numbers_data", "tech_jargon", "slang_casual", "clean_prose"]
        )
        lines.append(
            f"| {r['name']} | {er.get('non_word_1edit', 0):.1f}% | {er.get('non_word_2edit', 0):.1f}% | "
            f"{er.get('non_word_3edit', 0):.1f}% | {er.get('phonetic', 0):.1f}% | "
            f"{er.get('real_word', 0):.1f}% | {er.get('split_merge', 0):.1f}% | {b_str} |"
        )

    if err_rows:
        lines.extend(["", "## Models Skipped / Incompatible in Current Environment", ""])
        for r in err_rows:
            err_short = str(r.get("error", "")).splitlines()[0][:140]
            lines.append(f"- `{r['id']}` (`{r['hf_repo']}`, {r['params_m']}M): {err_short}")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote benchmark report to {out_md} ({len(ok_rows)} ok, {len(err_rows)} errored).")


if __name__ == "__main__":
    generate_report(ROOT / "benchmark" / "results.jsonl", ROOT / "docs" / "benchmark-report.md")
