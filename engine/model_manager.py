"""FlowFix 3-tier model manager: automatic download, hot-swap, and unused model cleanup."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RELEASE_REPO = os.environ.get("FLOWFIX_RELEASE_REPO", "JesusPanda/flowfix")
DEFAULT_RELEASE_TAG = os.environ.get("FLOWFIX_RELEASE_TAG", "models-v2")


@dataclass(frozen=True)
class TierSpec:
    id: str
    label: str
    checkpoint_dir: str
    hf_backbone: str
    asset_name: str
    params_m: float
    disk_mb: int
    vram_mb: int
    description: str


TIER_SPECS: Dict[str, TierSpec] = {
    "small": TierSpec(
        id="small",
        label="Small (17M — Low RAM)",
        checkpoint_dir="checkpoints/flowfix-two-tower-ettin17m",
        hf_backbone="jhu-clsp/ettin-encoder-17m",
        asset_name="flowfix-model-small.zip",
        params_m=17.3,
        disk_mb=20,
        vram_mb=52,
        description="Fastest & lightest (~1.2 ms GPU / 10 ms CPU, 0.00 broken/1k); ideal for low-RAM PCs.",
    ),
    "medium": TierSpec(
        id="medium",
        label="Medium (32M — Recommended)",
        checkpoint_dir="checkpoints/flowfix-two-tower-ettin32m",
        hf_backbone="jhu-clsp/ettin-encoder-32m",
        asset_name="flowfix-model-medium.zip",
        params_m=32.5,
        disk_mb=35,
        vram_mb=81,
        description="Default balance: 96.1% F0.5, 0.00 broken/1k, ~1.3 ms GPU / 16 ms CPU.",
    ),
    "large": TierSpec(
        id="large",
        label="Large (68M SpellEttin — Max Accuracy)",
        checkpoint_dir="checkpoints/flowfix-two-tower-ettin68m",
        hf_backbone="jhu-clsp/ettin-encoder-68m",
        asset_name="flowfix-model-large.zip",
        params_m=68.9,
        disk_mb=70,
        vram_mb=152,
        description="Best accuracy: 96.4% F0.5, 0.00 broken/1k, 93.8% phonetic (~2.2 ms GPU / 26 ms CPU).",
    ),
}

TIER_ORDER = ("small", "medium", "large")
WEIGHT_FILENAMES = ("two_tower_weights.safetensors", "two_tower_weights.pt")


def checkpoint_path(tier: str, root: Path = ROOT) -> Path:
    return root / TIER_SPECS[tier].checkpoint_dir


def has_checkpoint_weights(ckpt_dir: Path) -> bool:
    return any((ckpt_dir / name).exists() for name in WEIGHT_FILENAMES)


def is_checkpoint_installed(tier: str, root: Path = ROOT) -> bool:
    return has_checkpoint_weights(checkpoint_path(tier, root))


def hf_cache_dir_for(repo_id: str) -> Path:
    return Path.home() / ".cache" / "huggingface" / "hub" / ("models--" + repo_id.replace("/", "--"))


def is_tier_installed(tier: str, root: Path = ROOT) -> bool:
    return is_checkpoint_installed(tier, root)


def resolve_tier_runtime(tier: str, root: Path = ROOT) -> Tuple[str, str]:
    """Return (model_path_or_repo, architecture) for the requested tier."""
    spec = TIER_SPECS[tier]
    ckpt = checkpoint_path(tier, root)
    if has_checkpoint_weights(ckpt):
        return str(ckpt), "two_tower"
    return spec.hf_backbone, "mlm"


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _extract_checkpoint_zip(zip_path: Path, dst_dir: Path) -> bool:
    dst_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        # Guard against zip-slip paths
        for info in zf.infolist():
            name = info.filename.replace("\\", "/")
            if name.startswith("/") or ".." in Path(name).parts:
                raise ValueError(f"Unsafe path in zip: {info.filename}")
        zf.extractall(dst_dir)
    # If zip contained a single nested folder, hoist its files up
    if not has_checkpoint_weights(dst_dir):
        nested = [p for name in WEIGHT_FILENAMES for p in dst_dir.rglob(name)]
        if nested:
            src_parent = nested[0].parent
            for item in src_parent.iterdir():
                target = dst_dir / item.name
                if target.exists():
                    if target.is_dir():
                        shutil.rmtree(target)
                    else:
                        target.unlink()
                shutil.move(str(item), str(target))
    return has_checkpoint_weights(dst_dir) and (dst_dir / "ranker_config.json").exists()


def download_tier_if_needed(
    tier: str,
    root: Path = ROOT,
    on_progress: Optional[Callable[[str], None]] = None,
    release_tag: Optional[str] = None,
    force_redownload: bool = False,
) -> Tuple[str, str]:
    """Ensure the requested tier is available locally (downloading release pack or HF backbone).

    Download order:
      1. Already present locally in `checkpoints/flowfix-two-tower-*` (unless `force_redownload=True`) -> instant!
      2. Download `flowfix-model-<tier>.zip` from GitHub Release (`models-v*` channel via `gh` or HTTPS).
      3. Fallback: allow HuggingFace `from_pretrained` to fetch the ungated base MLM backbone cleanly.
    """
    spec = TIER_SPECS[tier]
    dst_dir = checkpoint_path(tier, root)
    if not force_redownload and has_checkpoint_weights(dst_dir):
        return str(dst_dir), "two_tower"

    tag = release_tag or DEFAULT_RELEASE_TAG
    if on_progress:
        on_progress(f"Downloading {spec.label} ({tag}, ~{spec.disk_mb} MB)...")

    tmp_dir = Path(tempfile.mkdtemp(prefix="flowfix_dl_"))
    zip_file = tmp_dir / spec.asset_name
    downloaded = False

    try:
        # Attempt 1: Explicit custom base URL (or public GitHub Release URL with optional token)
        base_url = os.environ.get("FLOWFIX_MODEL_BASE_URL", "").rstrip("/")
        token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        if base_url:
            url = f"{base_url}/{spec.asset_name}"
        else:
            url = f"https://github.com/{DEFAULT_RELEASE_REPO}/releases/download/{tag}/{spec.asset_name}"

        try:
            req = urllib.request.Request(url, headers={"User-Agent": "FlowFix-Daemon/0.1"})
            if token:
                req.add_header("Authorization", f"Bearer {token}")
            with urllib.request.urlopen(req, timeout=180) as resp:
                if resp.status == 200:
                    with zip_file.open("wb") as out:
                        shutil.copyfileobj(resp, out)
                    downloaded = zip_file.exists() and zip_file.stat().st_size > 1_000_000
        except Exception:
            downloaded = False

        # Attempt 2: Authenticated `gh release download` (works seamlessly on private GitHub repos!)
        if not downloaded and shutil.which("gh"):
            if on_progress:
                on_progress(f"Downloading {spec.asset_name} ({tag}) via GitHub CLI...")
            proc = subprocess.run(
                [
                    "gh", "release", "download", tag,
                    "--repo", DEFAULT_RELEASE_REPO,
                    "--pattern", spec.asset_name,
                    "--dir", str(tmp_dir),
                    "--clobber",
                ],
                capture_output=True,
                text=True,
                timeout=240,
            )
            if proc.returncode == 0 and zip_file.exists() and zip_file.stat().st_size > 1_000_000:
                downloaded = True

        if downloaded:
            if on_progress:
                on_progress(f"Extracting {spec.label}...")
            staged_dir = tmp_dir / "staged"
            if _extract_checkpoint_zip(zip_file, staged_dir):
                dst_dir.parent.mkdir(parents=True, exist_ok=True)
                backup_dir: Optional[Path] = None
                try:
                    if dst_dir.exists():
                        backup_dir = dst_dir.parent / f".{dst_dir.name}.bak_{os.getpid()}"
                        if backup_dir.exists():
                            shutil.rmtree(backup_dir, ignore_errors=True)
                        shutil.move(str(dst_dir), str(backup_dir))
                    shutil.move(str(staged_dir), str(dst_dir))
                    if backup_dir is not None and backup_dir.exists():
                        shutil.rmtree(backup_dir, ignore_errors=True)
                    return str(dst_dir), "two_tower"
                except Exception:
                    if backup_dir is not None and backup_dir.exists():
                        if dst_dir.exists():
                            shutil.rmtree(dst_dir, ignore_errors=True)
                        shutil.move(str(backup_dir), str(dst_dir))
                    raise
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Attempt 3: Ungated HuggingFace backbone fallback (always works online without GitHub auth!)
    if on_progress:
        on_progress(f"Fetching base backbone {spec.hf_backbone} from Hugging Face...")
    # Ensure HF Hub isn't forced offline when we actually need to download the fallback
    if os.environ.get("HF_HUB_OFFLINE") == "1" and not hf_cache_dir_for(spec.hf_backbone).exists():
        os.environ.pop("HF_HUB_OFFLINE", None)
    return spec.hf_backbone, "mlm"


def delete_other_tiers(
    keep_tier: str,
    root: Path = ROOT,
    clean_hf_cache: bool = False,
) -> Tuple[List[str], float]:
    """Delete checkpoints (and optional HF backbone caches) for all tiers EXCEPT `keep_tier`.

    Returns (deleted_tier_ids, freed_mb).
    """
    deleted: List[str] = []
    freed_bytes = 0

    for tid, spec in TIER_SPECS.items():
        if tid == keep_tier:
            continue
        removed_any = False

        ckpt = checkpoint_path(tid, root)
        if ckpt.exists():
            freed_bytes += _dir_size_bytes(ckpt)
            shutil.rmtree(ckpt, ignore_errors=True)
            removed_any = True

        if clean_hf_cache:
            hf_dir = hf_cache_dir_for(spec.hf_backbone)
            if hf_dir.exists():
                freed_bytes += _dir_size_bytes(hf_dir)
                shutil.rmtree(hf_dir, ignore_errors=True)
                removed_any = True

        if removed_any:
            deleted.append(tid)

    return deleted, round(freed_bytes / (1024.0 * 1024.0), 1)


def describe_tiers(active_tier: str, root: Path = ROOT) -> List[dict]:
    out = []
    for tid in TIER_ORDER:
        spec = TIER_SPECS[tid]
        ckpt = checkpoint_path(tid, root)
        installed = is_tier_installed(tid, root)
        actual_disk = round(_dir_size_bytes(ckpt) / (1024.0 * 1024.0), 1) if ckpt.exists() else spec.disk_mb
        out.append(
            {
                "id": spec.id,
                "label": spec.label,
                "params_m": spec.params_m,
                "disk_mb": actual_disk,
                "vram_mb": spec.vram_mb,
                "installed": installed,
                "active": tid == active_tier,
                "description": spec.description,
            }
        )
    return out
