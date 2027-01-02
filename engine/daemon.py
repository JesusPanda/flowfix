"""FlowFix local GPU inference daemon implementing docs/protocol.md (v1)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import secrets
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Literal, Optional, Union

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import __version__
from engine.corrector import EngineConfig, FlowFixEngine
from engine.model_manager import (
    DEFAULT_RELEASE_TAG,
    TIER_SPECS,
    delete_other_tiers,
    describe_tiers,
    download_tier_if_needed,
    has_checkpoint_weights,
    is_checkpoint_installed,
    resolve_tier_runtime,
)
from engine.scorers import BaseContextScorer, MLMScorer
from engine.two_tower import TwoTowerScorer
from engine.self_update import IDLE_SECONDS, SelfUpdater, restart
from engine.updater import UpdateManager

RESTART_TIER = "FLOWFIX_RESTART_TIER"  # Set for the process that takes over after an update
PINNED_CHROME_ORIGIN = "chrome-extension://edoihophemphcpaplfnflimocdnfmjom"

# ---------------------------------------------------------------------------
# Protocol v1 Pydantic models (matches docs/protocol.md sections 6b & 9)
# ---------------------------------------------------------------------------


class CorrectRequest(BaseModel):
    doc_version: int
    text_before: str
    target_word: str
    text_after: str = ""
    cursor_offset: int = 0
    mode: Literal["space", "delayed", "paragraph"] = "space"
    vault_terms: list[str] | None = None
    keystroke_ms: list[float] | None = None


class BatchWord(BaseModel):
    id: int
    word: str
    gap_after: str = ""


class BatchRequest(BaseModel):
    doc_version: int
    mode: Literal["delayed", "paragraph"] = "delayed"
    text_before: str
    words: list[BatchWord] = Field(min_length=1, max_length=8)
    text_after: str = ""
    cursor_offset: int = 0
    vault_terms: list[str] | None = None


class Rejection(BaseModel):
    typed: str
    suggested: str
    accepted: bool
    error_type: Literal["non_word", "real_word"] | None = None


class SelfCorrection(BaseModel):
    typed_before_backspace: str
    typed_after_backspace: str
    typed_before_complete: bool = True


class Forget(BaseModel):
    forget: Union[Literal["all"], List[str]]


Feedback = Union[Rejection, SelfCorrection, Forget]


class VaultVocab(BaseModel):
    vault: str
    titles: list[str] = []
    aliases: list[str] = []
    headings: list[str] = []
    tags: list[str] = []
    custom: list[str] = []


class ModelSelectRequest(BaseModel):
    tier: Literal["small", "medium", "large"]
    delete_others: bool = True


class UpdateInstallRequest(BaseModel):
    target: Literal["ui_obsidian", "ui_chrome", "model"]
    tag: Optional[str] = None


# ---------------------------------------------------------------------------
# Daemon state, persistence & dynamic tier switching
# ---------------------------------------------------------------------------


def _infer_tier_from_model(model_id: str) -> str:
    low = model_id.lower()
    if "17m" in low:
        return "small"
    if "32m" in low:
        return "medium"
    if "68m" in low or "roberta" in low:
        return "large"
    return "medium"


def load_saved_tier(state_file: Path, default: str = "medium") -> str:
    if not state_file.exists():
        return default
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
        t = data.get("active_tier")
        if t in TIER_SPECS:
            return t
    except Exception:
        pass
    return default


@contextmanager
def _long_lived_objects():
    """Keep the garbage collector away from everything created in here, which is meant to stay.

    The libraries and dictionaries are hundreds of thousands of objects. Walking them takes long enough to notice in the
    middle of someone's typing, and happens over and over while they are being created.
    """
    gc.unfreeze()  # Whatever this replaces must become collectable again, or its GPU memory is never released.
    gc.disable()
    try:
        yield
    finally:
        gc.enable()
        gc.collect()
        gc.freeze()


class DaemonState:
    def __init__(
        self,
        model_id: str,
        architecture: str,
        device: str,
        port: int,
        state_file: Path,
        active_tier: Optional[str] = None,
        trust_remote_code: bool = True,
        load_async: bool = False,
        root_dir: Path = ROOT,
        self_update: bool = False,
    ) -> None:
        self.root_dir = root_dir
        self.model_id = model_id
        self.architecture = architecture
        self.active_tier = active_tier or _infer_tier_from_model(model_id)
        self.model_version: str = DEFAULT_RELEASE_TAG
        self.updater = UpdateManager(root_dir=root_dir)
        self.device = device
        self.port = port
        self.state_file = state_file
        self.trust_remote_code = trust_remote_code
        self.instance_id = secrets.token_hex(4)
        self.status: Literal["loading", "ok", "error"] = "loading"
        self.model_status: Literal["ok", "downloading", "loading", "cleaning", "error"] = "loading"
        self.model_progress: str = "Loading initial model..."
        self.last_deleted_tiers: List[str] = []
        self.last_freed_mb: float = 0.0
        self.error_msg: Optional[str] = None
        self.vram_mb: Optional[float] = None
        self.engine: Optional[FlowFixEngine] = None
        self.lock = threading.Lock()
        self.switch_lock = threading.Lock()
        self.switching = False
        self.vault_snapshots: Dict[str, VaultVocab] = {}
        self.last_used = 0.0
        self.self_updater = SelfUpdater(root_dir, self.updater, __version__, enabled=self_update, is_idle=self._is_idle, restart=self._restart)

        if load_async:
            threading.Thread(target=self._load_initial, daemon=True).start()
        else:
            self._load_initial()

    def _is_idle(self) -> bool:
        return not self.switching and time.monotonic() - self.last_used > IDLE_SECONDS

    def _restart(self) -> None:
        # The arguments name the model it was first started with, and the user may have switched since
        if self.active_tier:
            os.environ[RESTART_TIER] = self.active_tier
        # Holding the lock, so that neither a correction nor saving what was learned is cut off
        with self.lock:
            restart()

    def _build_scorer(self, model_id: str, arch: str) -> Optional[BaseContextScorer]:
        if arch == "none":
            return None
        if arch == "two_tower":
            return TwoTowerScorer(model_id, device=self.device)
        if arch == "mlm":
            return MLMScorer(model_id, device=self.device, trust_remote_code=self.trust_remote_code)
        raise ValueError(f"Unsupported architecture: {arch}")

    def _build_and_warmup_scorer(self, model_id: str, arch: str) -> tuple[Optional[BaseContextScorer], Optional[float]]:
        """Build & warm up scorer on the target GPU, automatically falling back to CPU only if GPU fails."""
        scorer = self._build_scorer(model_id, arch)
        if scorer is None:
            return None, None
        try:
            scorer.warmup()
        except Exception:
            if self.device != "cpu":
                scorer.unload()
                self.device = "cpu"
                scorer = self._build_scorer(model_id, arch)
                if scorer is not None:
                    scorer.warmup()
            else:
                raise
        vram = round(scorer.vram_mb, 1) if self.device != "cpu" else None
        return scorer, vram

    def _make_config(self, arch: str, scorer: Optional[BaseContextScorer] = None) -> EngineConfig:
        cfg = EngineConfig()
        if arch == "two_tower":
            nw_m = getattr(scorer, "calibrated_non_word_margin", None)
            rw_m = getattr(scorer, "calibrated_real_word_margin", None)
            cfg.non_word_margin = float(nw_m) if nw_m is not None else -0.5
            cfg.real_word_margin = float(rw_m) if rw_m is not None else 1.6
        elif arch == "mlm":
            cfg.real_word_margin = 4.2
        return cfg

    def _load_initial(self) -> None:
        with _long_lived_objects():
            self._load_initial_model()

    def _load_initial_model(self) -> None:
        try:
            # If the selected tier checkpoint isn't downloaded yet and model_id wasn't explicitly custom,
            # attempt automatic download (falling back to HF backbone seamlessly).
            if self.active_tier in TIER_SPECS and self.architecture != "none":
                if not Path(self.model_id).exists() and self.model_id == TIER_SPECS[self.active_tier].hf_backbone:
                    self.model_status = "downloading"
                    self.model_id, self.architecture = download_tier_if_needed(
                        self.active_tier,
                        root=self.root_dir,
                        on_progress=lambda msg: setattr(self, "model_progress", msg),
                    )
            self.model_status = "loading"
            self.model_progress = f"Loading {TIER_SPECS.get(self.active_tier, TIER_SPECS['medium']).label}..."
            scorer, self.vram_mb = self._build_and_warmup_scorer(self.model_id, self.architecture)

            eng = FlowFixEngine(scorer=scorer, config=self._make_config(self.architecture, scorer))
            self._restore_personal_state(eng)
            self.engine = eng
            self.status = "ok"
            self.model_status = "ok"
            self.model_progress = ""
        except Exception as exc:
            self.status = "error"
            self.model_status = "error"
            self.error_msg = f"{type(exc).__name__}: {exc}"
            self.model_progress = self.error_msg

    def _perform_switch(
        self,
        tier: str,
        delete_others: bool,
        release_tag: Optional[str] = None,
        force_redownload: bool = False,
    ) -> dict:
        try:
            self.model_status = "downloading"
            self.model_progress = f"Preparing {TIER_SPECS[tier].label}..."

            new_model_id, new_arch = download_tier_if_needed(
                tier,
                root=self.root_dir,
                on_progress=lambda msg: setattr(self, "model_progress", msg),
                release_tag=release_tag,
                force_redownload=force_redownload,
            )

            self.model_status = "loading"
            self.model_progress = f"Loading {TIER_SPECS[tier].label} onto {self.device}..."

            # Unload previous scorer under engine lock before loading new one to keep peak VRAM tiny
            old_engine = self.engine
            old_model_id = self.model_id
            old_arch = self.architecture
            old_tier = self.active_tier
            gc.unfreeze()
            with self.lock:
                self.status = "loading"
                if old_engine is not None and old_engine.scorer is not None:
                    old_engine.scorer.unload()
                    old_engine.scorer = None

            try:
                with _long_lived_objects():
                    new_scorer, new_vram = self._build_and_warmup_scorer(new_model_id, new_arch)
                    new_eng = FlowFixEngine(
                        scorer=new_scorer,
                        config=self._make_config(new_arch, new_scorer),
                        candidates=old_engine.candidates if old_engine is not None else None,
                    )
            except Exception:
                # Attempt rollback to the previously working model so a corrupt replacement never bricks the daemon
                if old_engine is not None and old_arch != "none":
                    try:
                        with _long_lived_objects():
                            restored_scorer, restored_vram = self._build_and_warmup_scorer(old_model_id, old_arch)
                            old_engine.scorer = restored_scorer
                        with self.lock:
                            self.engine = old_engine
                            self.model_id = old_model_id
                            self.architecture = old_arch
                            self.active_tier = old_tier
                            self.vram_mb = restored_vram
                            self.status = "ok"
                    except Exception:
                        pass
                raise
            # Preserve personal learning & vault vocab seamlessly across model swap
            if old_engine is not None:
                new_eng.personal_allowlist = set(old_engine.personal_allowlist)
                new_eng.rejected_pairs = set(old_engine.rejected_pairs)
            else:
                self._restore_personal_state(new_eng)

            with self.lock:
                self.engine = new_eng
                self.model_id = new_model_id
                self.architecture = new_arch
                self.active_tier = tier
                if release_tag and new_arch == "two_tower":
                    self.model_version = release_tag
                self.vram_mb = new_vram
                self.rebuild_vault_vocab()
                self.status = "ok"

            deleted_tiers: List[str] = []
            freed_mb = 0.0
            # Only delete other fine-tuned checkpoints when the target fine-tuned checkpoint loaded
            # (never wipe good fine-tuned checkpoints on an HF base-model fallback, and leave shared
            # ~/.cache/huggingface untouched so other local ML projects aren't affected).
            if delete_others and new_arch == "two_tower":
                self.model_status = "cleaning"
                self.model_progress = "Deleting unused FlowFix checkpoints..."
                deleted_tiers, freed_mb = delete_other_tiers(tier, root=self.root_dir, clean_hf_cache=False)

            self.last_deleted_tiers = deleted_tiers
            self.last_freed_mb = freed_mb
            self.persist_personal_state()
            self.model_status = "ok"
            self.model_progress = (
                f"Switched to {TIER_SPECS[tier].label} (freed {freed_mb:.1f} MB)."
                if freed_mb > 0
                else f"Active: {TIER_SPECS[tier].label}."
            )
            return {
                "ok": True,
                "active_tier": self.active_tier,
                "status": "ok",
                "deleted_tiers": deleted_tiers,
                "freed_mb": freed_mb,
                "model": self.model_id,
                "vram_mb": self.vram_mb,
            }
        except Exception as exc:
            self.model_status = "error"
            self.error_msg = f"{type(exc).__name__}: {exc}"
            self.model_progress = self.error_msg
            if self.engine is None or self.engine.scorer is None:
                self.status = "error"
            return {
                "ok": False,
                "active_tier": self.active_tier,
                "status": "error",
                "detail": self.error_msg,
            }
        finally:
            self.switching = False

    def select_tier(
        self,
        tier: str,
        delete_others: bool = True,
        release_tag: Optional[str] = None,
        force_redownload: bool = False,
    ) -> tuple[int, dict]:
        if tier not in TIER_SPECS:
            return 422, {"detail": f"Unknown tier: {tier}"}
        with self.switch_lock:
            if self.switching:
                return 409, {"detail": "model switch already in progress"}
            self.switching = True

        # If target checkpoint is already local on disk and no forced update was asked, switch sync (~0.6s -> HTTP 200).
        already_local = (not force_redownload) and is_checkpoint_installed(tier, root=self.root_dir)
        if already_local:
            res = self._perform_switch(tier, delete_others=delete_others, release_tag=release_tag, force_redownload=False)
            return (200 if res.get("ok") else 500), res

        self.model_status = "downloading"
        self.model_progress = f"Downloading {TIER_SPECS[tier].label} (~{TIER_SPECS[tier].disk_mb} MB)..."
        threading.Thread(
            target=self._perform_switch,
            args=(tier, delete_others, release_tag, force_redownload),
            daemon=True,
        ).start()
        return 202, {
            "ok": True,
            "active_tier": self.active_tier,
            "target_tier": tier,
            "status": self.model_status,
            "progress": self.model_progress,
        }

    def _restore_personal_state(self, eng: FlowFixEngine) -> None:
        if not self.state_file.exists():
            return
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            if isinstance(data.get("model_version"), str) and data["model_version"]:
                self.model_version = data["model_version"]
            for w in data.get("allowlist", []):
                eng.add_allowlist_word(w)
            for pair in data.get("rejected_pairs", []):
                if isinstance(pair, list) and len(pair) == 2:
                    eng.rejected_pairs.add((str(pair[0]), str(pair[1])))
            for typed, targets in data.get("personal_confusions", {}).items():
                for corr, cnt in targets.items():
                    eng.candidates.personal_confusions[typed][corr] = float(cnt)
        except Exception:
            pass

    def persist_personal_state(self) -> None:
        if self.engine is None:
            return
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "active_tier": self.active_tier,
                "model_version": self.model_version,
                "allowlist": sorted(self.engine.personal_allowlist),
                "rejected_pairs": sorted([list(p) for p in self.engine.rejected_pairs]),
                "personal_confusions": {
                    k: dict(v) for k, v in self.engine.candidates.personal_confusions.items()
                },
            }
            self.state_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass

    def rebuild_vault_vocab(self) -> int:
        if self.engine is None:
            return 0
        protect_non_words: List[str] = []
        custom_all: List[str] = []
        for snap in self.vault_snapshots.values():
            protect_non_words.extend(snap.titles)
            protect_non_words.extend(snap.aliases)
            protect_non_words.extend(snap.tags)
            custom_all.extend(snap.custom)
        return self.engine.set_vault_terms(protect_non_words, custom_terms=custom_all)


def _decision_to_dict(dec) -> dict:
    out = {
        "action": dec.action,
        "confidence": round(float(dec.confidence), 4),
        "reason": dec.reason,
    }
    if dec.action == "replace":
        out["replacement"] = dec.replacement
        prefix = dec.reason.split(":", 1)[0]
        if prefix in ("non_word", "real_word"):
            out["error_type"] = prefix
    if dec.candidates:
        out["candidates"] = [{"word": w, "score": s} for w, s in dec.candidates]
    return out


def _is_allowed_origin(origin: Optional[str]) -> bool:
    if origin is None:
        return True
    allowed = {"app://obsidian.md", PINNED_CHROME_ORIGIN}
    extra = os.environ.get("FLOWFIX_ALLOWED_ORIGINS", "")
    if extra:
        allowed.update(o.strip() for o in extra.split(",") if o.strip())
    return origin in allowed


def create_app(
    model_id: str = "",
    architecture: str = "",
    device: str = "auto",
    port: int = 8765,
    state_file: Optional[Path] = None,
    active_tier: Optional[str] = None,
    trust_remote_code: bool = True,
    load_async: bool = False,
    root_dir: Path = ROOT,
    self_update: bool = False,
) -> FastAPI:
    device = resolve_device(device)
    st_file = state_file or (Path.home() / ".flowfix" / "personal_state.json")
    resolved_tier = active_tier or (_infer_tier_from_model(model_id) if model_id else "medium")
    if model_id and not architecture:
        architecture = "two_tower" if has_checkpoint_weights(Path(model_id)) else "mlm"
    elif not model_id or not architecture:
        tier_model, tier_arch = resolve_tier_runtime(resolved_tier, root=root_dir)
        model_id = model_id or tier_model
        architecture = architecture or tier_arch

    state = DaemonState(
        model_id=model_id,
        architecture=architecture,
        device=device,
        port=port,
        state_file=st_file,
        active_tier=resolved_tier,
        trust_remote_code=trust_remote_code,
        load_async=load_async,
        root_dir=root_dir,
        self_update=self_update,
    )

    app = FastAPI(title="FlowFix Daemon", version=__version__)
    app.state.flowfix = state
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        host = request.headers.get("host", "")
        origin = request.headers.get("origin")
        if host not in allowed_hosts or not _is_allowed_origin(origin):
            return JSONResponse({"detail": "forbidden"}, status_code=403)
        if request.method == "POST" and not request.headers.get("content-type", "").startswith("application/json"):
            return JSONResponse({"detail": "application/json required"}, status_code=415)
        return await call_next(request)

    def _health_payload() -> dict:
        display_model = Path(state.model_id).name if ("/" in state.model_id or "\\" in state.model_id) else state.model_id
        return {
            "status": state.status,
            "model": display_model,
            "tier": state.active_tier,
            "device": state.device,
            "vram_mb": state.vram_mb,
            "ready": state.status == "ok" and state.engine is not None,
            "version": __version__,
            "protocol": 1,
            "instance_id": state.instance_id,
            "can_forget": True,
        }

    def _models_payload() -> dict:
        return {
            "active_tier": state.active_tier,
            "status": state.model_status,
            "progress": state.model_progress,
            "deleted_tiers": state.last_deleted_tiers,
            "freed_mb": state.last_freed_mb,
            "tiers": describe_tiers(state.active_tier, root=state.root_dir),
        }

    def _handle_correct(req: CorrectRequest) -> tuple[int, dict]:
        if state.engine is None or state.status != "ok":
            return 503, {"detail": "model loading"}
        state.last_used = time.monotonic()
        with state.lock:
            dec = state.engine.correct_word(
                text_before=req.text_before,
                target_word=req.target_word,
                text_after=req.text_after,
                mode=req.mode,
                vault_terms=req.vault_terms,
                keystroke_ms=req.keystroke_ms,
            )
        body = _decision_to_dict(dec)
        body["doc_version"] = req.doc_version
        body["latency_ms"] = round(float(dec.latency_ms), 2)
        return 200, body

    def _handle_batch(req: BatchRequest) -> tuple[int, dict]:
        if state.engine is None or state.status != "ok":
            return 503, {"detail": "model loading"}
        t0 = time.perf_counter()
        state.last_used = time.monotonic()
        with state.lock:
            decisions = state.engine.correct_window(
                text_before=req.text_before,
                words=[w.word for w in req.words],
                gaps=[w.gap_after for w in req.words],
                text_after=req.text_after,
                mode=req.mode,
                vault_terms=req.vault_terms,
            )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return 200, {
            "doc_version": req.doc_version,
            "latency_ms": latency_ms,
            "results": [{**_decision_to_dict(dec), "id": w.id} for w, dec in zip(req.words, decisions)],
        }

    def _handle_feedback(fb: Feedback) -> tuple[int, dict]:
        if state.engine is None or state.status != "ok":
            return 503, {"detail": "model loading"}
        with state.lock:
            if isinstance(fb, Rejection):
                if not fb.accepted:
                    state.engine.record_rejection(fb.typed, fb.suggested, error_type=fb.error_type)
                kind = "rejection"
            elif isinstance(fb, Forget):
                if fb.forget == "all":
                    state.engine.forget_everything()
                else:
                    state.engine.forget_words(fb.forget)
                kind = "forget"
            else:
                state.engine.record_backspace_correction(
                    fb.typed_before_backspace,
                    fb.typed_after_backspace,
                    typed_before_complete=fb.typed_before_complete,
                )
                kind = "self_correction"
            state.persist_personal_state()
        return 200, {"ok": True, "kind": kind}

    def _handle_vault_vocab(vocab: VaultVocab) -> tuple[int, dict]:
        if state.engine is None or state.status != "ok":
            return 503, {"detail": "model loading"}
        t0 = time.perf_counter()
        with state.lock:
            state.vault_snapshots[vocab.vault] = vocab
            accepted = state.rebuild_vault_vocab()
        return 200, {
            "ok": True,
            "accepted": accepted,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    @app.get("/health")
    def health():
        return _health_payload()

    @app.get("/models")
    def get_models():
        return _models_payload()

    @app.post("/models/select")
    def select_model(req: ModelSelectRequest):
        code, body = state.select_tier(
            req.tier,
            delete_others=req.delete_others,
            release_tag=state.model_version,
        )
        return JSONResponse(body, status_code=code)

    @app.get("/updates")
    def check_updates(client_version: str = __version__, force: bool = False):
        found = state.updater.check_updates(
            current_ui_version=client_version,
            current_model_version=state.model_version,
            active_tier=state.active_tier,
            force=force,
        )
        if force:
            state.self_updater.wake()
        return {**found, "daemon": state.self_updater.describe()}

    @app.post("/updates/install")
    def install_update(req: UpdateInstallRequest):
        try:
            if req.target == "ui_obsidian":
                return JSONResponse(state.updater.fetch_obsidian_ui_bundle(tag=req.tag), status_code=200)
            if req.target == "ui_chrome":
                return JSONResponse(state.updater.install_chrome_ui_bundle(tag=req.tag), status_code=200)
            if req.target == "model":
                info = state.updater.check_updates(
                    current_ui_version=__version__,
                    current_model_version=state.model_version,
                    active_tier=state.active_tier,
                    force=True,
                )
                target_tag = req.tag or info["models"]["latest_tag"] or DEFAULT_RELEASE_TAG
                code, body = state.select_tier(
                    state.active_tier,
                    delete_others=True,
                    release_tag=target_tag,
                    force_redownload=True,
                )
                return JSONResponse(body, status_code=code)
            return JSONResponse({"detail": f"Unsupported target: {req.target}"}, status_code=422)
        except Exception as exc:
            return JSONResponse({"ok": False, "detail": f"{type(exc).__name__}: {exc}"}, status_code=500)

    @app.post("/correct")
    def correct(req: CorrectRequest):
        code, body = _handle_correct(req)
        return JSONResponse(body, status_code=code)

    @app.post("/correct-batch")
    def correct_batch(req: BatchRequest):
        code, body = _handle_batch(req)
        return JSONResponse(body, status_code=code)

    @app.post("/feedback")
    def feedback(fb: Feedback):
        code, body = _handle_feedback(fb)
        return JSONResponse(body, status_code=code)

    @app.post("/vault-vocab")
    def vault_vocab(vocab: VaultVocab):
        code, body = _handle_vault_vocab(vocab)
        return JSONResponse(body, status_code=code)

    @app.websocket("/ws")
    async def ws_endpoint(websocket: WebSocket):
        host = websocket.headers.get("host", "")
        origin = websocket.headers.get("origin")
        if host not in allowed_hosts or not _is_allowed_origin(origin):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        try:
            while True:
                msg = await websocket.receive_json()
                req_id = msg.get("id")
                mtype = msg.get("type")
                payload = msg.get("payload") or {}
                if mtype == "cancel":
                    continue
                if mtype == "health":
                    await websocket.send_json({"id": req_id, "type": "health", "status": 200, "payload": _health_payload()})
                elif mtype == "models":
                    await websocket.send_json({"id": req_id, "type": "models", "status": 200, "payload": _models_payload()})
                elif mtype == "correct":
                    code, body = _handle_correct(CorrectRequest(**payload))
                    await websocket.send_json({"id": req_id, "type": "correct", "status": code, "payload": body})
                elif mtype == "correct-batch":
                    code, body = _handle_batch(BatchRequest(**payload))
                    await websocket.send_json({"id": req_id, "type": "correct-batch", "status": code, "payload": body})
                elif mtype == "feedback":
                    shape = Rejection if "typed" in payload else Forget if "forget" in payload else SelfCorrection
                    fb = shape(**payload)
                    code, body = _handle_feedback(fb)
                    await websocket.send_json({"id": req_id, "type": "feedback", "status": code, "payload": body})
                elif mtype == "vault-vocab":
                    code, body = _handle_vault_vocab(VaultVocab(**payload))
                    await websocket.send_json({"id": req_id, "type": "vault-vocab", "status": code, "payload": body})
                else:
                    await websocket.send_json({"id": req_id, "type": mtype, "status": 422, "payload": {"detail": "unknown type"}})
        except WebSocketDisconnect:
            return

    return app


def resolve_device(requested: str) -> str:
    if requested and requested != "auto":
        return requested
    import torch
    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        return "mps"
    return "cpu"


def main() -> None:
    import uvicorn

    default_state_file = Path.home() / ".flowfix" / "personal_state.json"
    parser = argparse.ArgumentParser(description="FlowFix local GPU inference daemon")
    parser.add_argument("--tier", default=os.environ.get("FLOWFIX_TIER", ""), choices=["", "small", "medium", "large"])
    parser.add_argument("--model", default=os.environ.get("FLOWFIX_MODEL", ""))
    parser.add_argument("--arch", default=os.environ.get("FLOWFIX_ARCH", ""), choices=["", "two_tower", "mlm", "none"])
    parser.add_argument("--device", default=os.environ.get("FLOWFIX_DEVICE", "auto"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("FLOWFIX_PORT", "8765")))
    parser.add_argument("--state-file", default=str(default_state_file))
    parser.add_argument("--sync-load", action="store_true", help="Wait for model load before binding port")
    parser.add_argument("--no-self-update", action="store_true", help="Never replace this code with a newer release")
    parser.add_argument("--self-check", action="store_true", help="Load everything but the model, then exit. Run on a new version before it is used")
    args = parser.parse_args()
    if args.self_check:
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(model_id="none", architecture="none", device="cpu", port=args.port, state_file=Path(tmp) / "state.json")
            if app.state.flowfix.status != "ok":
                sys.exit(app.state.flowfix.error_msg)
        return
    self_update = not args.no_self_update and os.environ.get("FLOWFIX_SELF_UPDATE", "1") != "0"
    SelfUpdater(ROOT, UpdateManager(), __version__).before_start()
    restart_tier = os.environ.pop(RESTART_TIER, "")

    device = resolve_device(args.device)
    state_path = Path(args.state_file)
    if args.model:
        chosen_tier: Optional[str] = args.tier or None
        model_id = args.model
        arch = args.arch
    else:
        chosen_tier = restart_tier or args.tier or load_saved_tier(state_path, default="medium")
        tier_model, tier_arch = resolve_tier_runtime(chosen_tier)
        model_id = tier_model
        arch = args.arch or tier_arch

    app = create_app(
        model_id=model_id,
        architecture=arch,
        device=device,
        port=args.port,
        state_file=state_path,
        active_tier=chosen_tier,
        load_async=not args.sync_load,
        self_update=self_update,
    )
    state = app.state.flowfix
    state.self_updater.start(lambda: state.status)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
