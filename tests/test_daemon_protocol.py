"""Integration tests verifying engine/daemon.py conforms to docs/protocol.md v1."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import __version__
from engine.daemon import create_app


def make_client(arch: str = "mlm", model: str = "jhu-clsp/ettin-encoder-17m", device: str = "cpu") -> TestClient:
    tmp = Path(tempfile.mkdtemp()) / "state.json"
    app = create_app(
        model_id=model,
        architecture=arch,
        device=device,
        port=8765,
        state_file=tmp,
        load_async=False,
    )
    return TestClient(app, base_url="http://127.0.0.1:8765")


def run_all_tests(arch: str = "mlm", model: str = "jhu-clsp/ettin-encoder-17m", device: str = "cpu") -> None:
    client = make_client(arch=arch, model=model, device=device)

    # 1. Health endpoint
    r = client.get("/health")
    assert r.status_code == 200, r.text
    h = r.json()
    assert h["status"] == "ok" and h["ready"] is True and h["protocol"] == 1
    if device.startswith("cuda"):
        assert h["vram_mb"] is not None and h["vram_mb"] > 0
    print("[PASS] /health:", h)

    # 2. Security middleware: evil Origin, unpinned Chrome ext, evil Host, non-JSON POST, Obsidian & pinned Chrome Ext
    assert client.get("/health", headers={"Origin": "https://evil.com"}).status_code == 403
    assert client.get("/health", headers={"Origin": "chrome-extension://bad/path"}).status_code == 403
    assert client.get("/health", headers={"Origin": "chrome-extension://abcdefghijklmnopabcdefghijklmnop"}).status_code == 403
    assert client.get("/health", headers={"Host": "evil.com:8765"}).status_code == 403
    assert client.get("/health", headers={"Origin": "app://obsidian.md"}).status_code == 200
    assert client.get("/health", headers={"Origin": "chrome-extension://edoihophemphcpaplfnflimocdnfmjom"}).status_code == 200
    assert client.post("/correct", content="x=1", headers={"Content-Type": "application/x-www-form-urlencoded"}).status_code == 415
    print("[PASS] Security middleware (Origin/Host/Content-Type/Pinned-Chrome-Ext)")

    # 3. Single-word /correct with high confidence on typos
    for before, typo, after, expected in [
        ("I will meet you at ", "teh", " station.", "the"),
        ("Let us check the ", "wringly", " spelled word.", "wrongly"),
        ("We need to do more ", "reasehrh", " on this.", "research"),
        ("Clear the local ", "kash", " and run the benchmark.", "cache"),
    ]:
        resp = client.post(
            "/correct",
            headers={"Origin": "app://obsidian.md"},
            json={
                "doc_version": 101,
                "text_before": before,
                "target_word": typo,
                "text_after": after,
                "mode": "space",
            },
        )
        assert resp.status_code == 200, resp.text
        d = resp.json()
        assert d["doc_version"] == 101
        print(f"  /correct {typo!r} -> {d.get('replacement', d['action'])} (conf={d['confidence']}, reason={d['reason']})")
        assert d["action"] == "replace" and d["replacement"].lower() == expected
        assert d["error_type"] == "non_word"
        assert d["confidence"] >= 0.60, f"Confidence too low for plugin: {d}"
    print("[PASS] /correct non-word calibration >= 0.60")

    # 4. /correct-batch with real-word fix ('world' -> 'word') when right context arrives
    resp = client.post(
        "/correct-batch",
        json={
            "doc_version": 202,
            "mode": "delayed",
            "text_before": "Fix the badly written ",
            "words": [
                {"id": 0, "word": "world", "gap_after": " "},
                {"id": 1, "word": "in", "gap_after": " "},
            ],
            "text_after": "this sentence.",
        },
    )
    assert resp.status_code == 200
    b = resp.json()
    assert b["doc_version"] == 202 and len(b["results"]) == 2
    r0 = b["results"][0]
    print("  /correct-batch world->word:", r0)
    assert r0["id"] == 0 and r0["action"] == "replace" and r0["replacement"] == "word"
    assert r0["error_type"] == "real_word" and r0["confidence"] >= 0.90
    print("[PASS] /correct-batch delayed real-word fix")

    # 5. /vault-vocab: splits "Kaelen Vance" and "project/flowfix", and a note named "World"
    # MUST NOT protect dictionary word "world"!
    rv = client.post(
        "/vault-vocab",
        json={
            "vault": "School",
            "titles": ["Kaelen Vance", "World"],
            "aliases": ["Zettelkasten"],
            "headings": ["Some typo heading"],
            "tags": ["project/flowfix"],
            "custom": ["Annicch"],
        },
    )
    assert rv.status_code == 200 and rv.json()["ok"] is True
    # "Kaelen" alone must be protected
    rk = client.post(
        "/correct",
        json={"doc_version": 301, "text_before": "I talked to ", "target_word": "Kaelen", "text_after": " today."},
    ).json()
    assert rk["action"] == "keep", rk
    # "flowfix" alone must be protected
    rf = client.post(
        "/correct",
        json={"doc_version": 302, "text_before": "Installing ", "target_word": "flowfix", "text_after": " now."},
    ).json()
    assert rf["action"] == "keep", rf
    # "World" title must NOT block real-word correction of "world" -> "word"
    rw = client.post(
        "/correct-batch",
        json={
            "doc_version": 303,
            "mode": "delayed",
            "text_before": "Fix the badly written ",
            "words": [{"id": 0, "word": "world", "gap_after": " "}],
            "text_after": "in this sentence.",
        },
    ).json()
    assert rw["results"][0]["action"] == "replace" and rw["results"][0]["replacement"] == "word", rw
    print("[PASS] /vault-vocab splitting & non-word-only protection")

    # 6. /feedback: rejecting a real_word fix does NOT allowlist the word globally;
    # rejecting a non_word fix DOES allowlist it.
    fb1 = client.post(
        "/feedback",
        json={"typed": "blorptastic", "suggested": "fantastic", "accepted": False, "error_type": "non_word"},
    )
    assert fb1.status_code == 200 and fb1.json()["kind"] == "rejection"
    assert "blorptastic" in client.app.state.flowfix.engine.personal_allowlist

    fb2 = client.post(
        "/feedback",
        json={"typed": "know", "suggested": "now", "accepted": False, "error_type": "real_word"},
    )
    assert fb2.status_code == 200 and fb2.json()["kind"] == "rejection"
    assert "know" not in client.app.state.flowfix.engine.personal_allowlist
    assert ("know", "now") in client.app.state.flowfix.engine.rejected_pairs

    fb3 = client.post(
        "/feedback",
        json={"typed_before_backspace": "becuase", "typed_after_backspace": "because", "typed_before_complete": True},
    )
    assert fb3.status_code == 200 and fb3.json()["kind"] == "self_correction"
    print("[PASS] /feedback rejection split & self-correction learning")

    # 6b. /feedback can also take it all back, one word at a time or everything
    engine = client.app.state.flowfix.engine
    assert client.get("/health").json()["can_forget"] is True
    client.post("/feedback", json={"typed": "Hsrd", "suggested": "hard", "accepted": False, "error_type": "non_word"})
    assert client.post("/correct", json={"doc_version": 1, "text_before": "it is ", "target_word": "hsrd"}).json()["action"] == "keep"
    fb4 = client.post("/feedback", json={"forget": ["hsrd"]})
    assert fb4.status_code == 200 and fb4.json()["kind"] == "forget"
    assert not {"hsrd", "Hsrd"} & engine.personal_allowlist and ("hsrd", "hard") not in engine.rejected_pairs
    assert client.post("/correct", json={"doc_version": 2, "text_before": "it is ", "target_word": "hsrd"}).json()["action"] == "replace"
    assert "blorptastic" in engine.personal_allowlist and ("know", "now") in engine.rejected_pairs

    assert client.post("/feedback", json={"forget": "some"}).status_code == 422
    with client.websocket_connect("/ws", headers={"host": "127.0.0.1:8765"}) as ws:
        ws.send_json({"id": 1, "type": "feedback", "payload": {"forget": "all"}})
        assert ws.receive_json()["payload"] == {"ok": True, "kind": "forget"}
    assert not engine.personal_allowlist and not engine.rejected_pairs and not engine.candidates.personal_confusions
    saved = json.loads(client.app.state.flowfix.state_file.read_text(encoding="utf-8"))
    assert saved["allowlist"] == [] and saved["rejected_pairs"] == [] and saved["personal_confusions"] == {}
    print("[PASS] /feedback forgets single words and everything")

    # 7. /models endpoint & validation
    gm = client.get("/models")
    assert gm.status_code == 200
    mdata = gm.json()
    assert mdata["active_tier"] in ("small", "medium", "large")
    assert len(mdata["tiers"]) == 3
    assert [t["id"] for t in mdata["tiers"]] == ["small", "medium", "large"]
    assert client.post("/models/select", json={"tier": "giant"}).status_code == 422
    print("[PASS] /models catalog & /models/select validation")

    # 8. /updates dual-channel endpoint (UI v* vs Models models-v*)
    gu = client.get("/updates", params={"client_version": "0.1.0"})
    assert gu.status_code == 200
    udata = gu.json()
    assert udata["ui"]["channel"] == "ui"
    assert udata["models"]["channel"] == "models"
    assert "update_available" in udata["ui"] and "update_available" in udata["models"]
    assert udata["daemon"]["current_version"] == __version__ and udata["daemon"]["note"] == "automatic updates are off"
    assert client.post("/updates/install", json={"target": "invalid"}).status_code == 422
    print("[PASS] /updates dual-channel check (UI vs Models):", udata["ui"]["latest_tag"], "/", udata["models"]["latest_tag"])
    print("\nALL DAEMON PROTOCOL TESTS PASSED!")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="mlm")
    p.add_argument("--model", default="jhu-clsp/ettin-encoder-17m")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    run_all_tests(arch=a.arch, model=a.model, device=a.device)
