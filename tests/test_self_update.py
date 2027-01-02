"""The daemon replacing its own code (engine/self_update.py), in throwaway folders and without network or model."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import self_update
from engine.self_update import ASSET, SelfUpdater
from engine.updater import UpdateManager

WORKS = "print('fine')"


def code(version: str, daemon: str = WORKS) -> Dict[str, str]:
    return {"engine/__init__.py": f'__version__ = "{version}"\n', "engine/daemon.py": daemon}


class Sandbox:
    """A daemon folder at 0.1.0 and the releases it finds."""

    def __init__(self, tmp: Path) -> None:
        self.tmp, self.root = tmp, tmp / "daemon"
        self.releases = UpdateManager(root_dir=self.root, repo="me/flowfix")
        self.releases._cached_at = time.time()
        self.restarts = 0
        self.write(self.root, code("0.1.0"))
        (self.root / "checkpoints").mkdir()

    @staticmethod
    def write(folder: Path, files: Dict[str, str]) -> None:
        for name, text in files.items():
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_text(text, encoding="utf-8")

    def publish(self, version: str, files: Optional[Dict[str, str]] = None, digest: Optional[str] = None) -> None:
        bundle = self.tmp / f"v{version}.zip"
        with zipfile.ZipFile(bundle, "w") as zf:
            for name, text in (files or code(version)).items():
                zf.writestr(name, text)
        real = "sha256:" + hashlib.sha256(bundle.read_bytes()).hexdigest()
        asset = {"name": ASSET, "digest": real if digest is None else digest}
        self.releases._cached_releases.append({"tag_name": f"v{version}", "assets": [asset]})

    def daemon(self, **options) -> SelfUpdater:
        """As if started now, from the code that is there."""
        def restart() -> None:
            self.restarts += 1
        return SelfUpdater(self.root, self.releases, self.version(), restart=restart, **options)

    def version(self) -> str:
        return (self.root / "engine" / "__init__.py").read_text(encoding="utf-8").split('"')[1]

    def git(self, *args: str, cwd: Optional[Path] = None) -> str:
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false", "-c", "core.autocrlf=false"]
        return subprocess.run(["git", *identity, *args], cwd=cwd or self.root, check=True, capture_output=True, text=True).stdout.strip()


@contextmanager
def sandbox() -> Iterator[Sandbox]:
    saved = self_update._download_release_asset
    with tempfile.TemporaryDirectory() as tmp:
        self_update._download_release_asset = lambda repo, tag, name, dst: shutil.copyfile(Path(tmp) / f"{tag}.zip", dst)
        try:
            yield Sandbox(Path(tmp))
        finally:
            self_update._download_release_asset = saved


def test_installs_the_newest_release_and_restarts() -> None:
    with sandbox() as box:
        box.publish("0.1.1")
        box.publish("0.1.10")
        box.publish("0.1.9")
        box.releases._cached_releases.append({"tag_name": "v0.2.0", "assets": []})  # Without daemon code
        daemon = box.daemon()
        assert daemon.describe() == {"current_version": "0.1.0", "latest_version": "0.1.10", "update_available": True}
        assert daemon.update() is True
        assert (box.version(), box.restarts) == ("0.1.10", 1)
        assert (box.root / "checkpoints").is_dir()

        new = box.daemon()
        new.before_start()
        new.settle(works=True)
        assert new.describe() == {"current_version": "0.1.10", "latest_version": "0.1.10", "update_available": False}
        for _ in range(5):  # Later starts do not count
            new.before_start()
        assert new.update() is False
        assert (box.version(), box.restarts) == ("0.1.10", 1)


def test_bad_downloads_change_nothing() -> None:
    cases: List[tuple] = [
        ({"digest": "sha256:" + "0" * 64}, "does not match its checksum"),
        ({"digest": ""}, "no checksum"),
        ({"files": {**code("0.1.1"), "../evil.py": ""}}, "unexpected file"),
        ({"files": {**code("0.1.1"), "engine/../../evil.py": ""}}, "unexpected file"),
        ({"files": {**code("0.1.1"), "README.md": ""}}, "unexpected file"),
        ({"files": code("0.1.2")}, "another version"),
        ({"files": code("0.1.1", "import not_installed_here.part")}, "needs the Python package 'not_installed_here'"),
        ({"files": code("0.1.1", "raise SystemExit('broken')")}, "test start failed (broken)"),
    ]
    for release, reason in cases:
        with sandbox() as box:
            box.publish("0.1.1", **release)
            daemon = box.daemon()
            assert daemon.update() is False
            assert reason in daemon.describe()["note"], daemon.describe()
            assert (box.version(), box.restarts) == ("0.1.0", 0)
            assert not (box.root / ".update" / "pending.json").exists()
            assert not (box.tmp / "evil.py").exists() and not (box.root / "evil.py").exists()
            # Repeated every few hours, but logged once
            daemon.update()
            assert len((box.root / ".update" / "log.txt").read_text(encoding="utf-8").splitlines()) == 1


def test_waits_until_typing_stops() -> None:
    with sandbox() as box:
        box.publish("0.1.1")
        asked: List[str] = []

        def is_idle() -> bool:
            asked.append(box.version())
            return len(asked) == 2

        assert box.daemon(is_idle=is_idle).update() is True
        assert asked == ["0.1.0", "0.1.0"] and box.version() == "0.1.1"


def test_goes_back_when_the_new_version_does_not_work() -> None:
    with sandbox() as box:  # The model does not load
        box.publish("0.1.1")
        box.daemon().update()
        new = box.daemon()
        new.before_start()
        new.settle(works=False)
        assert (box.version(), box.restarts) == ("0.1.0", 2)
        old = box.daemon()
        old.before_start()
        old.settle(works=True)
        assert old.update() is False, "installed the same release again"
        assert old.describe()["note"] == "v0.1.1 did not work here, so it went back"
        box.publish("0.1.2")
        assert old.update() is True and box.version() == "0.1.2"

    with sandbox() as box:  # It ends before the model has loaded, again and again
        box.publish("0.1.1")
        box.daemon().update()
        for _ in range(self_update.MAX_STARTS):
            box.daemon().before_start()
            assert box.version() == "0.1.1"
        box.daemon().before_start()
        assert (box.version(), box.restarts) == ("0.1.0", 2)

    with sandbox() as box:  # The model was broken before as well, so that is not the update's fault
        box.publish("0.1.1")
        daemon = box.daemon()
        daemon.model_worked = False
        daemon.update()
        box.daemon().settle(works=False)
        assert (box.version(), box.restarts) == ("0.1.1", 1)


def test_can_be_turned_off() -> None:
    with sandbox() as box:
        box.publish("0.1.1")
        daemon = box.daemon(enabled=False)
        daemon._run(lambda: "ok")
        assert box.version() == "0.1.0"
        assert daemon.describe()["note"] == "automatic updates are off"


def test_git_clones_only_fast_forward() -> None:
    def clone(box: Sandbox) -> None:
        """`box.root` becomes a clone of me/flowfix at 0.1.0, which has since released 0.1.1."""
        origin = box.tmp / "me" / "flowfix"
        shutil.rmtree(box.root)
        box.write(origin, {**code("0.1.0"), "README.md": "old", ".gitignore": "/.update/\n"})
        box.git("init", "-q", "-b", "master", cwd=origin)
        box.git("add", ".", cwd=origin)
        box.git("commit", "-qm", "0.1.0", cwd=origin)
        box.git("clone", "-q", origin.as_posix(), str(box.root), cwd=box.tmp)
        box.write(origin, {**code("0.1.1"), "README.md": "new"})
        box.git("commit", "-qam", "0.1.1", cwd=origin)
        box.git("tag", "v0.1.1", cwd=origin)
        box.publish("0.1.1")

    with sandbox() as box:
        clone(box)
        before = box.git("rev-parse", "HEAD")
        (box.root / "mine.txt").write_text("untracked", encoding="utf-8")
        daemon = box.daemon()
        assert daemon.update() is True, daemon.note
        assert box.version() == "0.1.1" and (box.root / "README.md").read_text(encoding="utf-8") == "new"
        assert box.git("status", "--porcelain") == "?? mine.txt" and box.git("rev-parse", "--abbrev-ref", "HEAD") == "master"
        box.daemon().settle(works=False)
        assert box.version() == "0.1.0" and box.git("rev-parse", "HEAD") == before
        assert (box.root / "mine.txt").exists()

    def change(box: Sandbox) -> None:
        (box.root / "README.md").write_text("mine", encoding="utf-8")

    def commit(box: Sandbox) -> None:
        change(box)
        box.git("commit", "-qam", "mine")

    for prepare, reason in (
        (change, "has changes of its own"),
        (commit, "has commits the release does not"),
        (lambda box: box.git("checkout", "-qb", "work"), "is on another branch"),
        (lambda box: box.git("remote", "set-url", "origin", "https://example.invalid/some/flowfix"), "comes from another repository"),
    ):
        with sandbox() as box:
            clone(box)
            prepare(box)
            before = box.git("rev-parse", "HEAD"), (box.root / "README.md").read_text(encoding="utf-8")
            daemon = box.daemon()
            assert daemon.update() is False
            assert reason in (daemon.note or ""), daemon.note
            assert before == (box.git("rev-parse", "HEAD"), (box.root / "README.md").read_text(encoding="utf-8"))
            assert (box.version(), box.restarts) == ("0.1.0", 0)


if __name__ == "__main__":
    for test_name, test in list(globals().items()):
        if test_name.startswith("test_"):
            test()
            print(f"[PASS] {test_name}")
