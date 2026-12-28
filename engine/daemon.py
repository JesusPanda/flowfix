"""FlowFix local GPU inference daemon implementing docs/protocol.md (v1)."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import threading
import time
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
from engine.scorers import BaseContextScorer, MLMScorer
from engine.two_tower import TwoTowerScorer

# ---------------------------------------------------------------------------
# Protocol v1 Pydantic models (matches docs/protocol.md section 9 verbatim)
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


Feedback = Union[Rejection, SelfCorrection]


class VaultVocab(BaseModel):
    vault: str
    titles: list[str] = []
    aliases: list[str] = []
    headings: list[str] = []
    tags: list[str] = []
    custom: list[str] = []


# ---------------------------------------------------------------------------
# Daemon state & persistence
# ---------------------------------------------------------------------------


class DaemonState:
    def __init__(
        self,
        model_id: str,
        architecture: str,
        device: str,
        port: int,
        state_file: Path,
        trust_remote_code: bool = True,
        load_async: bool = False,
    ) -> None:
        self.model_id = model_id
        self.architecture = architecture
        self.device = device
        self.port = port
        self.state_file = state_file
        self.trust_remote_code = trust_remote_code
        self.instance_id = secrets.token_hex(4)
        self.status: Literal["loading", "ok", "error"] = "loading"
        self.error_msg: Optional[str] = None
        self.vram_mb: Optional[float] = None
        self.engine: Optional[FlowFixEngine] = None
        self.lock = threading.Lock()
        self.vault_snapshots: Dict[str, VaultVocab] = {}

        if load_async:
            threading.Thread(target=self._load_engine, daemon=True).start()
        else:
            self._load_engine()

    def _build_scorer(self) -> Optional[BaseContextScorer]:
        if self.architecture == "none":
            return None
        if self.architecture == "two_tower":
            return TwoTowerScorer(self.model_id, device=self.device)
        if self.architecture == "mlm":
            return MLMScorer(self.model_id, device=self.device, trust_remote_code=self.trust_remote_code)
        raise ValueError(f"Unsupported architecture: {self.architecture}")

    def _load_engine(self) -> None:
        try:
            scorer = self._build_scorer()
            if scorer is not None:
                scorer.warmup()
                self.vram_mb = round(scorer.vram_mb, 1) if self.device.startswith("cuda") else None
            else:
                self.vram_mb = None

            cfg = EngineConfig()
            if self.architecture == "two_tower":
                cfg.non_word_margin = -0.5
                cfg.real_word_margin = 1.6
            elif self.architecture == "causal":
                cfg.real_word_margin = 4.6
            elif self.architecture == "mlm":
                cfg.real_word_margin = 4.2

            eng = FlowFixEngine(scorer=scorer, config=cfg)
            self._restore_personal_state(eng)
            self.engine = eng
            self.status = "ok"
        except Exception as exc:
            self.status = "error"
            self.error_msg = f"{type(exc).__name__}: {exc}"

    def _restore_personal_state(self, eng: FlowFixEngine) -> None:
        if not self.state_file.exists():
            return
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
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


MODEL_TIERS = {
    "small": ("checkpoints/flowfix-two-tower-ettin17m", "jhu-clsp/ettin-encoder-17m"),
    "medium": ("checkpoints/flowfix-two-tower-ettin32m", "jhu-clsp/ettin-encoder-32m"),
    "large": ("checkpoints/flowfix-two-tower-roberta", "FacebookAI/roberta-base"),
}


def resolve_tier(tier: str) -> tuple[str, str]:
    """Return (model_path_or_repo, architecture) for 'small' | 'medium' | 'large'."""
    rel_ckpt, fallback_repo = MODEL_TIERS[tier]
    ckpt = ROOT / rel_ckpt
    if (ckpt / "two_tower_weights.pt").exists():
        return str(ckpt), "two_tower"
    return fallback_repo, "mlm"


PINNED_CHROME_ORIGIN = "chrome-extension://edoihophemphcpaplfnflimocdnfmjom"


def _is_allowed_origin(origin: Optional[str]) -> bool:
    if origin is None:
        return True
    allowed = {"app://obsidian.md", PINNED_CHROME_ORIGIN}
    extra = os.environ.get("FLOWFIX_ALLOWED_ORIGINS", "")
    if extra:
        allowed.update(o.strip() for o in extra.split(",") if o.strip())
    return origin in allowed


def create_app(
    model_id: str = "jhu-clsp/ettin-encoder-68m",
    architecture: str = "mlm",
    device: str = "cuda:0",
    port: int = 8765,
    state_file: Optional[Path] = None,
    trust_remote_code: bool = True,
    load_async: bool = False,
) -> FastAPI:
    st_file = state_file or (Path.home() / ".flowfix" / "personal_state.json")
    state = DaemonState(
        model_id=model_id,
        architecture=architecture,
        device=device,
        port=port,
        state_file=st_file,
        trust_remote_code=trust_remote_code,
        load_async=load_async,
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
        return {
            "status": state.status,
            "model": state.model_id,
            "device": state.device,
            "vram_mb": state.vram_mb,
            "ready": state.status == "ok" and state.engine is not None,
            "version": __version__,
            "protocol": 1,
            "instance_id": state.instance_id,
        }

    def _handle_correct(req: CorrectRequest) -> tuple[int, dict]:
        if state.engine is None or state.status != "ok":
            return 503, {"detail": "model loading"}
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
        # Easy-first order per protocol v1 section 4:
        # Pass 1: fix non-words first, updating working window so Pass 2 judges real words on clean context!
        working_words = [w.word for w in req.words]
        results_by_idx: Dict[int, dict] = {}

        with state.lock:
            eng = state.engine
            # Pass 1: non-words
            for i, bw in enumerate(req.words):
                if eng.candidates.is_known_word(bw.word):
                    continue
                before = req.text_before + "".join(
                    working_words[j] + req.words[j].gap_after for j in range(i)
                )
                after = bw.gap_after + "".join(
                    working_words[j] + req.words[j].gap_after for j in range(i + 1, len(req.words))
                ) + req.text_after
                dec = eng.correct_word(
                    text_before=before,
                    target_word=bw.word,
                    text_after=after,
                    mode=req.mode,
                    vault_terms=req.vault_terms,
                )
                if dec.action == "replace":
                    working_words[i] = dec.replacement
                d = _decision_to_dict(dec)
                d["id"] = bw.id
                results_by_idx[i] = d

            # Pass 2: real words (evaluated against already-cleaned non-word neighbors!)
            for i, bw in enumerate(req.words):
                if i in results_by_idx:
                    continue
                before = req.text_before + "".join(
                    working_words[j] + req.words[j].gap_after for j in range(i)
                )
                after = bw.gap_after + "".join(
                    working_words[j] + req.words[j].gap_after for j in range(i + 1, len(req.words))
                ) + req.text_after
                dec = eng.correct_word(
                    text_before=before,
                    target_word=bw.word,
                    text_after=after,
                    mode=req.mode,
                    vault_terms=req.vault_terms,
                )
                if dec.action == "replace":
                    working_words[i] = dec.replacement
                d = _decision_to_dict(dec)
                d["id"] = bw.id
                results_by_idx[i] = d

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        ordered = [results_by_idx[i] for i in range(len(req.words))]
        return 200, {
            "doc_version": req.doc_version,
            "latency_ms": latency_ms,
            "results": ordered,
        }

    def _handle_feedback(fb: Feedback) -> tuple[int, dict]:
        if state.engine is None or state.status != "ok":
            return 503, {"detail": "model loading"}
        with state.lock:
            if isinstance(fb, Rejection):
                if not fb.accepted:
                    state.engine.record_rejection(fb.typed, fb.suggested, error_type=fb.error_type)
                kind = "rejection"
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
                elif mtype == "correct":
                    code, body = _handle_correct(CorrectRequest(**payload))
                    await websocket.send_json({"id": req_id, "type": "correct", "status": code, "payload": body})
                elif mtype == "correct-batch":
                    code, body = _handle_batch(BatchRequest(**payload))
                    await websocket.send_json({"id": req_id, "type": "correct-batch", "status": code, "payload": body})
                elif mtype == "feedback":
                    fb = Rejection(**payload) if "typed" in payload else SelfCorrection(**payload)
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


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="FlowFix local GPU inference daemon")
    parser.add_argument("--tier", default=os.environ.get("FLOWFIX_TIER", "large"), choices=["small", "medium", "large"])
    parser.add_argument("--model", default=os.environ.get("FLOWFIX_MODEL", ""))
    parser.add_argument("--arch", default=os.environ.get("FLOWFIX_ARCH", ""), choices=["", "two_tower", "mlm", "none"])
    parser.add_argument("--device", default=os.environ.get("FLOWFIX_DEVICE", "cuda:0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("FLOWFIX_PORT", "8765")))
    parser.add_argument("--state-file", default=str(Path.home() / ".flowfix" / "personal_state.json"))
    parser.add_argument("--sync-load", action="store_true", help="Wait for model load before binding port")
    args = parser.parse_args()

    tier_model, tier_arch = resolve_tier(args.tier)
    model_id = args.model or tier_model
    arch = args.arch or tier_arch

    app = create_app(
        model_id=model_id,
        architecture=arch,
        device=args.device,
        port=args.port,
        state_file=Path(args.state_file),
        load_async=not args.sync_load,
    )
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
