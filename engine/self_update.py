"""Lets the daemon replace its own code with a newer release, and go back if that release does not work here.

Only `engine/` is replaced. Models, the Python environment and what was learned from the user stay as they are. Working
files and a short log are in `.update/` next to `engine/`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from engine.updater import CHECK_INTERVAL_SECONDS, UpdateManager, _download_release_asset, parse_version_tuple

ASSET = "flowfix-daemon.zip"
FIRST_CHECK_SECONDS = 60
IDLE_SECONDS = 30
SELF_CHECK_TIMEOUT = 300
# Starts that may end without a loaded model before the update is taken back. One can be the user closing it.
MAX_STARTS = 2
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class UpdateError(Exception):
    """A reason the user can read."""


def restart() -> None:
    """Start this program again with the same arguments."""
    args = [sys.executable, *sys.orig_argv[1:]]
    if os.name == "posix":
        # Keeps the process ID, so launchd and systemd do not notice
        os.execv(sys.executable, args)
    subprocess.Popen(args)
    os._exit(0)


class SelfUpdater:
    def __init__(
        self,
        root: Path,
        releases: UpdateManager,
        version: str,
        enabled: bool = True,
        is_idle: Callable[[], bool] = lambda: True,
        restart: Callable[[], None] = restart,
    ) -> None:
        self.root, self.releases, self.version = root, releases, version
        self.enabled, self.is_idle, self.restart = enabled, is_idle, restart
        self.work = root / ".update"
        self.note: Optional[str] = None
        """What keeps it from updating, or what it is doing. Shown to the user."""
        self.model_worked = True
        """Without this, a model that was broken before the update would count against the update."""
        self._wake = threading.Event()

    # ---- Reporting ----

    def describe(self) -> Dict[str, Any]:
        found = self._newest(self.releases.cached_releases)
        failed = [t for t in self._refused() if parse_version_tuple(t) > parse_version_tuple(self.version)]
        note = self.note or (None if self.enabled else "automatic updates are off")
        if not note and not found and failed:
            note = f"{failed[-1]} did not work here, so it went back"
        return {
            "current_version": self.version,
            "latest_version": found["tag_name"].lstrip("v") if found else self.version,
            "update_available": found is not None,
            **({"note": note} if note else {}),
        }

    def _log(self, text: str) -> None:
        try:
            self.work.mkdir(exist_ok=True)
            with (self.work / "log.txt").open("a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}\n")
        except OSError:
            pass

    # ---- Looking for releases ----

    def _newest(self, releases: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """The newest release with daemon code that is newer than this one and did not fail here before."""
        refused = self._refused()
        fit = [
            r for r in releases
            if re.fullmatch(r"v\d+\.\d+\.\d+", str(r.get("tag_name")))
            and not r.get("prerelease")
            and r["tag_name"] not in refused
            and parse_version_tuple(r["tag_name"]) > parse_version_tuple(self.version)
            and any(a.get("name") == ASSET for a in r.get("assets") or [])
        ]
        return max(fit, key=lambda r: parse_version_tuple(r["tag_name"]), default=None)

    def _refused(self) -> List[str]:
        return [str(t) for t in self._read("refused.json").get("tags") or []]

    def start(self, model_state: Callable[[], str]) -> None:
        """Runs in the background from here on. `model_state` is "loading", "ok" or "error"."""
        threading.Thread(target=self._run, args=(model_state,), daemon=True, name="self-update").start()

    def wake(self) -> None:
        """Look again now."""
        self._wake.set()

    def _run(self, model_state: Callable[[], str]) -> None:
        while model_state() == "loading":
            time.sleep(0.5)
        self.model_worked = model_state() == "ok"
        self.settle(self.model_worked)
        if not self.enabled:
            return
        self._wake.wait(FIRST_CHECK_SECONDS)
        while True:
            self._wake.clear()
            self.update()
            self._wake.wait(CHECK_INTERVAL_SECONDS)

    def update(self) -> bool:
        """Install the newest release, if there is one. Normally does not return after that."""
        try:
            found = self._newest(self.releases._get_releases())
        except Exception:
            return False  # No network. There is nothing to tell that the apps do not already say.
        if found is None:
            return False
        tag, before = found["tag_name"], self.note
        try:
            git = self._git_plan(tag)
            self.note = f"preparing {tag}"
            staged = self._stage(found)
            self._test_start(staged)
            self.note = f"{tag} installs when you stop typing"
            while not self.is_idle():
                time.sleep(1)
            self.note = f"installing {tag}"
            self._swap(staged, tag, git)
        except Exception as exc:
            self.note = f"{tag} was not installed: {exc if isinstance(exc, UpdateError) else f'{type(exc).__name__}: {exc}'}"
            if self.note != before:  # It is tried again every few hours
                self._log(self.note)
            return False
        self._log(f"installed {tag} over v{self.version}, restarting")
        self.restart()
        return True

    # ---- Preparing ----

    def _stage(self, release: Dict[str, Any]) -> Path:
        tag = release["tag_name"]
        asset = next(a for a in release["assets"] if a.get("name") == ASSET)
        digest = str(asset.get("digest") or "")
        if not digest.startswith("sha256:"):
            raise UpdateError("GitHub gave no checksum to verify it with")
        staged = self.work / "new"
        shutil.rmtree(staged, ignore_errors=True)
        staged.mkdir(parents=True)
        bundle = self.work / ASSET
        _download_release_asset(self.releases.repo, tag, ASSET, bundle)
        try:
            if hashlib.sha256(bundle.read_bytes()).hexdigest() != digest.removeprefix("sha256:").lower():
                raise UpdateError("the download does not match its checksum")
            with zipfile.ZipFile(bundle) as zf:
                for name in zf.namelist():
                    parts = name.replace("\\", "/").split("/")
                    if parts[0] != "engine" or ".." in parts or ":" in name:
                        raise UpdateError(f"unexpected file in the download: {name}")
                zf.extractall(staged)
        finally:
            bundle.unlink(missing_ok=True)
        init = (staged / "engine" / "__init__.py").read_text(encoding="utf-8")
        if f'__version__ = "{tag[1:]}"' not in init:
            raise UpdateError("the download holds another version")
        return staged

    def _test_start(self, staged: Path) -> None:
        """Everything but the model, in a process of its own: a missing package must show up before the swap."""
        proc = subprocess.run(
            [sys.executable, str(staged / "engine" / "daemon.py"), "--self-check"],
            cwd=staged,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=SELF_CHECK_TIMEOUT,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"},
            creationflags=_NO_WINDOW,
        )
        if proc.returncode != 0:
            last = (proc.stderr.strip().splitlines() or ["no error message"])[-1]
            missing = re.search(r"No module named '([^'.]+)", last)
            raise UpdateError(f"it needs the Python package '{missing[1]}'" if missing else f"its test start failed ({last[:200]})")

    # ---- Git clones ----

    def _git(self, *args: str) -> str:
        proc = subprocess.run(
            ["git", "-C", str(self.root), *args],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, creationflags=_NO_WINDOW,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        )
        if proc.returncode != 0:
            raise UpdateError(f"git {args[0]} failed ({(proc.stderr.strip().splitlines() or ['no error message'])[-1][:200]})")
        return proc.stdout.strip()

    def _git_plan(self, tag: str) -> bool:
        """Whether this is a Git clone. Refuses one that holds anything a plain fast-forward could not keep."""
        if not (self.root / ".git").exists():
            return False
        if shutil.which("git") is None:
            raise UpdateError("this is a Git clone, and git is not installed")
        by_hand = "this Git clone {}, so update it yourself"
        if self._git("rev-parse", "--abbrev-ref", "HEAD") not in ("master", "main"):
            raise UpdateError(by_hand.format("is on another branch"))
        if self._git("status", "--porcelain", "--untracked-files=no"):
            raise UpdateError(by_hand.format("has changes of its own"))
        remote = self._git("remote", "get-url", "origin")
        if not re.search(rf"(^|[/:]){re.escape(self.releases.repo)}(\.git)?/?$", remote, re.IGNORECASE):
            raise UpdateError(by_hand.format("comes from another repository"))
        self._git("fetch", "--quiet", "origin", "tag", tag, "--no-tags")
        if self._git("rev-list", "--count", f"{tag}..HEAD") != "0":
            raise UpdateError(by_hand.format("has commits the release does not"))
        return True

    # ---- Swapping ----

    def _swap(self, staged: Path, tag: str, git: bool) -> None:
        pending: Dict[str, Any] = {"tag": tag, "starts": 0, "model_worked": self.model_worked}
        if git:
            pending["commit"] = self._git("rev-parse", "HEAD")
            self._write("pending.json", pending)
            try:
                self._git("merge", "--ff-only", "--quiet", tag)
            except Exception:
                self._remove("pending.json")
                raise
            return
        current, previous = self.root / "engine", self.work / "previous"
        shutil.rmtree(previous, ignore_errors=True)
        self._write("pending.json", pending)
        try:
            os.replace(current, previous)
            try:
                os.replace(staged / "engine", current)
            except OSError:
                os.replace(previous, current)
                raise
        except OSError:
            self._remove("pending.json")
            raise

    def before_start(self) -> None:
        """Call before anything else. Takes back an update after which the daemon never got to work."""
        pending = self._read("pending.json")
        if not pending:
            return
        pending["starts"] = int(pending.get("starts", 0)) + 1
        self._write("pending.json", pending)
        if pending["starts"] > MAX_STARTS:
            self._take_back(pending, "it did not start")

    def settle(self, works: bool) -> None:
        """Call once the model has loaded or failed to."""
        pending = self._read("pending.json")
        if not pending:
            return
        if works or not pending.get("model_worked", True):
            self._remove("pending.json")
            self._log(f"{pending.get('tag')} works")
        else:
            self._take_back(pending, "it could not load the model")

    def _take_back(self, pending: Dict[str, Any], reason: str) -> None:
        tag = pending.get("tag")
        # First, so that no failure below can lead to installing it again
        self._write("refused.json", {"tags": [*self._refused(), tag]})
        self._remove("pending.json")
        try:
            if "commit" in pending:
                # `--keep` stops rather than lose a change made since
                self._git("reset", "--keep", pending["commit"])
            else:
                current, previous, broken = self.root / "engine", self.work / "previous", self.work / "broken"
                shutil.rmtree(broken, ignore_errors=True)
                os.replace(current, broken)
                os.replace(previous, current)
        except Exception as exc:
            self.note = f"{tag} does not work here, and going back failed: {exc}"
            self._log(self.note)
            return
        self._log(f"went back from {tag}, because {reason}")
        self.restart()

    # ---- Small files ----

    def _read(self, name: str) -> Dict[str, Any]:
        try:
            data = json.loads((self.work / name).read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _write(self, name: str, data: Dict[str, Any]) -> None:
        self.work.mkdir(exist_ok=True)
        tmp = self.work / f"{name}.tmp"
        tmp.write_text(json.dumps(data), encoding="utf-8")
        os.replace(tmp, self.work / name)

    def _remove(self, name: str) -> None:
        (self.work / name).unlink(missing_ok=True)
