"""Convert local Two-Tower checkpoints to compact BF16 and package zip bundles for GitHub Releases."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import torch
from transformers import AutoConfig

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.model_manager import TIER_ORDER, TIER_SPECS, checkpoint_path, download_tier_if_needed


def ensure_backbone_config(ckpt_dir: Path, hf_backbone: str) -> None:
    """Save backbone config.json inside the checkpoint so it loads 100% offline without HF Hub."""
    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.exists():
        cfg = AutoConfig.from_pretrained(hf_backbone, trust_remote_code=True)
        if hasattr(cfg, "auto_map"):
            cfg.auto_map = None
        cfg.save_pretrained(str(ckpt_dir))


def verify_offline_load(ckpt_dir: Path, tier: str) -> None:
    """Prove checkpoint loads 100% offline with a completely empty HF_HOME."""
    import os

    empty_hf = Path(tempfile.mkdtemp(prefix="flowfix_empty_hf_"))
    try:
        env = dict(os.environ)
        env["HF_HOME"] = str(empty_hf)
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        code = (
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "from engine.two_tower import TwoTowerScorer; "
            "sc = TwoTowerScorer(sys.argv[2], device='cpu'); "
            "sc.warmup(); "
            "print('[PASS OFFLINE EMPTY HF_HOME]', sys.argv[3], round(sc.param_count_m, 2), 'M')"
        )
        subprocess.run([sys.executable, "-c", code, str(ROOT), str(ckpt_dir), tier], env=env, check=True)
    finally:
        shutil.rmtree(empty_hf, ignore_errors=True)


def convert_to_bf16(ckpt_dir: Path) -> float:
    weights_path = ckpt_dir / "two_tower_weights.pt"
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    bf16_state = {
        k: (v.to(torch.bfloat16) if torch.is_floating_point(v) else v)
        for k, v in state.items()
    }
    tmp = weights_path.with_suffix(".bf16.tmp")
    torch.save(bf16_state, tmp)
    tmp.replace(weights_path)
    return weights_path.stat().st_size / (1024.0 * 1024.0)


def zip_checkpoint(ckpt_dir: Path, out_zip: Path) -> float:
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for f in sorted(ckpt_dir.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(ckpt_dir))
    return out_zip.stat().st_size / (1024.0 * 1024.0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="models-v1")
    p.add_argument("--repo", default="JesusPanda/flowfix")
    p.add_argument("--upload", action="store_true", help="Create/update GitHub release and upload model zips")
    p.add_argument("--fetch-missing", action="store_true", help="Download missing tiers from existing release before repacking")
    args = p.parse_args()

    out_dir = Path(tempfile.mkdtemp(prefix="flowfix_release_"))
    work_root = Path(tempfile.mkdtemp(prefix="flowfix_work_"))
    zips = []
    try:
        for tid in TIER_ORDER:
            spec = TIER_SPECS[tid]
            local_ckpt = checkpoint_path(tid, ROOT)
            if (local_ckpt / "two_tower_weights.pt").exists():
                ckpt = local_ckpt
            elif args.fetch_missing:
                p_str, arch = download_tier_if_needed(tid, root=work_root)
                if arch != "two_tower":
                    print(f"Skipping {tid}: could not fetch two_tower checkpoint ({p_str})")
                    continue
                ckpt = Path(p_str)
            else:
                print(f"Skipping {tid}: not found at {local_ckpt}")
                continue
            ensure_backbone_config(ckpt, spec.hf_backbone)
            mb_w = convert_to_bf16(ckpt)
            verify_offline_load(ckpt, tid)
            zpath = out_dir / spec.asset_name
            mb_z = zip_checkpoint(ckpt, zpath)
            zips.append(zpath)
            print(f"[{tid}] BF16 weights={mb_w:.1f} MB -> {spec.asset_name}={mb_z:.1f} MB", flush=True)

        if args.upload and zips:
            view = subprocess.run(["gh", "release", "view", args.tag, "--repo", args.repo], capture_output=True)
            if view.returncode != 0:
                subprocess.run(
                    [
                        "gh", "release", "create", args.tag,
                        "--repo", args.repo,
                        "--title", f"FlowFix {args.tag}",
                        "--notes", "FlowFix v0.1.0: Obsidian plugin, Chrome MV3 extension, and Small/Medium/Large self-contained Two-Tower model packs.",
                    ],
                    check=True,
                )
            cmd = ["gh", "release", "upload", args.tag, "--repo", args.repo, "--clobber"] + [str(z) for z in zips]
            subprocess.run(cmd, check=True)
            print(f"Uploaded {len(zips)} self-contained model packs to {args.repo} release {args.tag}!", flush=True)
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)
        shutil.rmtree(work_root, ignore_errors=True)


if __name__ == "__main__":
    main()
