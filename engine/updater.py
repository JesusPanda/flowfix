"""FlowFix dual-channel GitHub Releases updater (UI channel `v*` vs Model channel `models-v*`)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPO = os.environ.get("FLOWFIX_RELEASE_REPO", "JesusPanda/flowfix")
CACHE_TTL_SECONDS = 6 * 3600

_SEMVER_RE = re.compile(r"(\d+)(?:\.(\d+))?(?:\.(\d+))?")


def parse_version_tuple(tag_or_ver: str) -> Tuple[int, int, int]:
    """Extract comparable numeric version tuple from 'v0.1.2', '0.1.2', 'models-v2', etc."""
    m = _SEMVER_RE.search(tag_or_ver or "")
    if not m:
        return (0, 0, 0)
    return (
        int(m.group(1) or 0),
        int(m.group(2) or 0),
        int(m.group(3) or 0),
    )


def _fetch_releases_raw(repo: str = DEFAULT_REPO) -> List[Dict[str, Any]]:
    """Fetch GitHub Releases list (supports both public HTTPS and private repos via `gh` / `GITHUB_TOKEN`)."""
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    url = f"https://api.github.com/repos/{repo}/releases?per_page=20"
    try:
        req = urllib.request.Request(
            url,
            headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": "FlowFix-Daemon/0.1",
            },
        )
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(req, timeout=15) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                if isinstance(data, list):
                    return data
    except Exception:
        pass

    if shutil.which("gh"):
        proc = subprocess.run(
            ["gh", "api", f"repos/{repo}/releases?per_page=20"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout)
            if isinstance(data, list):
                return data

    raise RuntimeError(f"Could not query GitHub releases for {repo}")


def _download_release_asset(repo: str, tag: str, asset_name: str, dst_path: Path) -> None:
    """Download a single release asset to `dst_path` (HTTPS + optional token, fallback to `gh`)."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    url = f"https://github.com/{repo}/releases/download/{tag}/{asset_name}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "FlowFix-Daemon/0.1"})
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(req, timeout=90) as resp:
            if resp.status == 200:
                with dst_path.open("wb") as f:
                    shutil.copyfileobj(resp, f)
                if dst_path.exists() and dst_path.stat().st_size > 0:
                    return
    except Exception:
        pass

    if shutil.which("gh"):
        proc = subprocess.run(
            [
                "gh", "release", "download", tag,
                "--repo", repo,
                "--pattern", asset_name,
                "--dir", str(dst_path.parent),
                "--clobber",
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode == 0 and dst_path.exists() and dst_path.stat().st_size > 0:
            return

    raise RuntimeError(f"Failed to download {asset_name} from {repo}@{tag}")


class UpdateManager:
    """Manages independent UI (`v*`) and Model (`models-v*`) update checks and installs."""

    def __init__(self, repo: str = DEFAULT_REPO, root_dir: Path = ROOT) -> None:
        self.repo = repo
        self.root_dir = root_dir
        self._cached_at: float = 0.0
        self._cached_releases: List[Dict[str, Any]] = []

    def _get_releases(self, force: bool = False) -> List[Dict[str, Any]]:
        now = time.time()
        if not force and self._cached_releases and (now - self._cached_at) < CACHE_TTL_SECONDS:
            return self._cached_releases
        releases = _fetch_releases_raw(self.repo)
        self._cached_releases = [r for r in releases if not r.get("draft")]
        self._cached_at = now
        return self._cached_releases

    def _latest_for_prefix(self, releases: List[Dict[str, Any]], prefix: str) -> Optional[Dict[str, Any]]:
        matching = [
            r for r in releases
            if isinstance(r.get("tag_name"), str) and r["tag_name"].startswith(prefix)
        ]
        if not matching:
            return None
        matching.sort(key=lambda r: parse_version_tuple(r["tag_name"]), reverse=True)
        return matching[0]

    def check_updates(
        self,
        current_ui_version: str,
        current_model_version: str,
        active_tier: str,
        force: bool = False,
    ) -> Dict[str, Any]:
        checked_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            releases = self._get_releases(force=force)
        except Exception as exc:
            return {
                "checked_at": checked_at,
                "error": str(exc),
                "ui": {
                    "channel": "ui",
                    "current_version": current_ui_version,
                    "latest_version": current_ui_version,
                    "latest_tag": f"v{current_ui_version.lstrip('v')}",
                    "update_available": False,
                    "published_at": None,
                    "release_notes": "",
                },
                "models": {
                    "channel": "models",
                    "active_tier": active_tier,
                    "current_version": current_model_version,
                    "latest_version": current_model_version,
                    "latest_tag": current_model_version,
                    "update_available": False,
                    "published_at": None,
                    "release_notes": "",
                },
            }

        ui_rel = self._latest_for_prefix(releases, "v")
        model_rel = self._latest_for_prefix(releases, "models-v")

        if ui_rel:
            ui_tag = ui_rel["tag_name"]
            ui_latest_ver = ui_tag.lstrip("v")
            ui_avail = parse_version_tuple(ui_latest_ver) > parse_version_tuple(current_ui_version)
            ui_info = {
                "channel": "ui",
                "current_version": current_ui_version,
                "latest_version": ui_latest_ver,
                "latest_tag": ui_tag,
                "update_available": ui_avail,
                "published_at": ui_rel.get("published_at"),
                "release_notes": (ui_rel.get("body") or "").strip()[:400],
            }
        else:
            ui_info = {
                "channel": "ui",
                "current_version": current_ui_version,
                "latest_version": current_ui_version,
                "latest_tag": f"v{current_ui_version.lstrip('v')}",
                "update_available": False,
                "published_at": None,
                "release_notes": "",
            }

        if model_rel:
            m_tag = model_rel["tag_name"]
            m_avail = parse_version_tuple(m_tag) > parse_version_tuple(current_model_version)
            m_info = {
                "channel": "models",
                "active_tier": active_tier,
                "current_version": current_model_version,
                "latest_version": m_tag,
                "latest_tag": m_tag,
                "update_available": m_avail,
                "published_at": model_rel.get("published_at"),
                "release_notes": (model_rel.get("body") or "").strip()[:400],
            }
        else:
            m_info = {
                "channel": "models",
                "active_tier": active_tier,
                "current_version": current_model_version,
                "latest_version": current_model_version,
                "latest_tag": current_model_version,
                "update_available": False,
                "published_at": None,
                "release_notes": "",
            }

        return {
            "checked_at": checked_at,
            "ui": ui_info,
            "models": m_info,
        }

    def fetch_obsidian_ui_bundle(self, tag: Optional[str] = None) -> Dict[str, Any]:
        """Download main.js, manifest.json, styles.css from latest UI release (never touches models!)."""
        releases = self._get_releases(force=True)
        ui_rel = self._latest_for_prefix(releases, "v") if not tag else next(
            (r for r in releases if r.get("tag_name") == tag), None
        )
        if not ui_rel:
            raise RuntimeError("No UI release (v*) found on GitHub")
        rel_tag = ui_rel["tag_name"]

        tmp_dir = Path(tempfile.mkdtemp(prefix="flowfix_obs_upd_"))
        try:
            files: Dict[str, str] = {}
            for fname in ("main.js", "manifest.json", "styles.css"):
                fpath = tmp_dir / fname
                _download_release_asset(self.repo, rel_tag, fname, fpath)
                files[fname] = fpath.read_text(encoding="utf-8")
            manifest = json.loads(files["manifest.json"])
            return {
                "ok": True,
                "target": "ui_obsidian",
                "tag": rel_tag,
                "version": str(manifest.get("version", rel_tag.lstrip("v"))),
                "files": files,
            }
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def install_chrome_ui_bundle(self, tag: Optional[str] = None, chrome_dist_dir: Optional[Path] = None) -> Dict[str, Any]:
        """Download & extract flowfix-chrome-extension.zip into chrome-extension/dist (never touches models!)."""
        releases = self._get_releases(force=True)
        ui_rel = self._latest_for_prefix(releases, "v") if not tag else next(
            (r for r in releases if r.get("tag_name") == tag), None
        )
        if not ui_rel:
            raise RuntimeError("No UI release (v*) found on GitHub")
        rel_tag = ui_rel["tag_name"]

        dist_dir = chrome_dist_dir or (self.root_dir / "chrome-extension" / "dist")
        tmp_dir = Path(tempfile.mkdtemp(prefix="flowfix_chr_upd_"))
        try:
            zpath = tmp_dir / "flowfix-chrome-extension.zip"
            _download_release_asset(self.repo, rel_tag, "flowfix-chrome-extension.zip", zpath)
            stage_dir = tmp_dir / "extracted"
            stage_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zpath, "r") as zf:
                for info in zf.infolist():
                    norm = info.filename.replace("\\", "/")
                    if norm.startswith("/") or ".." in Path(norm).parts:
                        raise ValueError(f"Unsafe zip entry: {info.filename}")
                zf.extractall(stage_dir)
            if not (stage_dir / "manifest.json").exists():
                raise RuntimeError("Downloaded Chrome extension zip missing manifest.json")
            manifest = json.loads((stage_dir / "manifest.json").read_text(encoding="utf-8"))

            dist_dir.mkdir(parents=True, exist_ok=True)
            # Replace contents cleanly
            for item in dist_dir.iterdir():
                if item.is_dir():
                    shutil.rmtree(item)
                else:
                    item.unlink()
            for item in stage_dir.iterdir():
                dst = dist_dir / item.name
                if item.is_dir():
                    shutil.copytree(item, dst)
                else:
                    shutil.copy2(item, dst)

            return {
                "ok": True,
                "target": "ui_chrome",
                "tag": rel_tag,
                "version": str(manifest.get("version", rel_tag.lstrip("v"))),
                "reload_required": True,
                "dist_dir": str(dist_dir),
            }
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
