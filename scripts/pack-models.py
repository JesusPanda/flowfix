"""Convert local Two-Tower checkpoints to compact BF16 and package zip bundles for GitHub Releases."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.model_manager import TIER_ORDER, TIER_SPECS, checkpoint_path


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
    p.add_argument("--tag", default="v0.1.0")
    p.add_argument("--repo", default="JesusPanda/flowfix")
    p.add_argument("--upload", action="store_true", help="Create/update GitHub release and upload model zips")
    args = p.parse_args()

    out_dir = Path(tempfile.mkdtemp(prefix="flowfix_release_"))
    zips = []
    try:
        for tid in TIER_ORDER:
            spec = TIER_SPECS[tid]
            ckpt = checkpoint_path(tid, ROOT)
            if not (ckpt / "two_tower_weights.pt").exists():
                print(f"Skipping {tid}: not found at {ckpt}")
                continue
            mb_w = convert_to_bf16(ckpt)
            zpath = out_dir / spec.asset_name
            mb_z = zip_checkpoint(ckpt, zpath)
            zips.append(zpath)
            print(f"[{tid}] BF16 weights={mb_w:.1f} MB -> {spec.asset_name}={mb_z:.1f} MB")

        if args.upload and zips:
            view = subprocess.run(["gh", "release", "view", args.tag, "--repo", args.repo], capture_output=True)
            if view.returncode != 0:
                subprocess.run(
                    [
                        "gh", "release", "create", args.tag,
                        "--repo", args.repo,
                        "--title", f"FlowFix {args.tag}",
                        "--notes", "FlowFix v0.1.0: Obsidian plugin, Chrome MV3 extension, and Small/Medium/Large fine-tuned Two-Tower model packs.",
                    ],
                    check=True,
                )
            cmd = ["gh", "release", "upload", args.tag, "--repo", args.repo, "--clobber"] + [str(z) for z in zips]
            subprocess.run(cmd, check=True)
            print(f"Uploaded {len(zips)} model packs to {args.repo} release {args.tag}!")
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
