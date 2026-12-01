"""comfy_client tests with mocked HTTP and WebSocket: no ComfyUI or GPU needed."""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from surfaceviz import comfy_client as cc  # noqa: E402

WF = json.loads((ROOT / "workflows" / "surfaceviz_harmonise_api.json").read_text())


class FakeResp:
    def __init__(self, status=200, js=None, content=b""):
        self.status_code, self._js, self.content = status, js, content
        self.text = json.dumps(js) if js is not None else ""

    def json(self):
        return self._js

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(self.status_code)


class FakeWS:
    def __init__(self, messages):
        self.messages = list(messages)
        self.closed = False

    def recv(self):
        return self.messages.pop(0)

    def close(self):
        self.closed = True


def png(color=(10, 200, 30), size=(64, 48)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def fake_server(monkeypatch):
    """Simulates ComfyUI: records requests, returns canned responses."""
    calls = {"post": [], "get": []}
    pid = "prompt-123"

    def post(url, **kw):
        calls["post"].append((url, kw))
        if url.endswith("/upload/image"):
            name = kw["files"]["image"][0]
            return FakeResp(js={"name": name, "subfolder": "", "type": "input"})
        if url.endswith("/prompt"):
            return FakeResp(js={"prompt_id": pid, "number": 1, "node_errors": {}})
        raise AssertionError(url)

    def get(url, params=None, **kw):
        calls["get"].append((url, params))
        if url.endswith(f"/history/{pid}"):
            out_id = cc.find_node(calls["post"][-1][1]["json"]["prompt"], "OUTPUT")
            return FakeResp(js={pid: {"outputs": {out_id: {"images": [
                {"filename": "surfaceviz_00001_.png", "subfolder": "surfaceviz", "type": "output"}]}}}})
        if url.endswith("/view"):
            return FakeResp(content=png())
        raise AssertionError(url)

    monkeypatch.setattr(cc.requests, "post", post)
    monkeypatch.setattr(cc.requests, "get", get)
    ws = FakeWS([
        b"\x00\x00\x00\x01binary-preview",                                # ignored
        json.dumps({"type": "status", "data": {"status": {}}}),
        json.dumps({"type": "executing", "data": {"node": "12", "prompt_id": pid}}),
        json.dumps({"type": "executing", "data": {"node": None, "prompt_id": "other"}}),  # not ours
        json.dumps({"type": "executing", "data": {"node": None, "prompt_id": pid}}),      # done
    ])
    monkeypatch.setattr(cc.ComfyClient, "_open_ws", lambda self: ws)
    return calls, ws


def test_find_node_by_title():
    assert cc.find_node(WF, "SAMPLER") == "12"
    assert WF[cc.find_node(WF, "GROW_FEATHER")]["class_type"] == "GrowFeatherMaskMSI"
    with pytest.raises(KeyError):
        cc.find_node(WF, "NOPE")


def test_workflow_titles_required_by_client_exist():
    for t in ["ROOM_IMAGE", "FLOOR_MASK_IMAGE", "GROW_FEATHER", "POSITIVE", "NEGATIVE",
              "CONTROLNET_APPLY", "SAMPLER", "OUTPUT", "DEPTH"]:
        cc.find_node(WF, t)


def test_fit_multiple_of_8():
    a = np.zeros((960, 1280, 3), np.uint8)
    out = cc._fit(a, 768, Image.LANCZOS)
    assert out.shape[1] == 768 and out.shape[0] % 8 == 0 and out.shape[1] % 8 == 0


def test_run_inpaint_end_to_end_mocked(fake_server):
    calls, ws = fake_server
    client = cc.ComfyClient("http://fake:8188")
    img = np.zeros((480, 640, 3), np.uint8)
    mask = np.zeros((480, 640), np.uint8); mask[300:] = 255
    out = client.run_inpaint(img, mask, mode="harmonise", denoise=0.4, seed=7)

    assert out.shape == (48, 64, 3) and tuple(out[0, 0]) == (10, 200, 30)
    uploads = [c for c in calls["post"] if c[0].endswith("/upload/image")]
    assert len(uploads) == 2                                   # room + mask
    sent = [c for c in calls["post"] if c[0].endswith("/prompt")][0][1]["json"]
    wf = sent["prompt"]
    assert sent["client_id"] == client.client_id
    assert wf[cc.find_node(wf, "SAMPLER")]["inputs"]["denoise"] == 0.4
    assert wf[cc.find_node(wf, "SAMPLER")]["inputs"]["seed"] == 7
    assert wf[cc.find_node(wf, "ROOM_IMAGE")]["inputs"]["image"].startswith("sv_room_")
    assert ws.closed and ws.messages == []                     # consumed up to "done"
    assert WF["12"]["inputs"]["seed"] == 42                    # template not mutated


def test_generative_forces_full_denoise(fake_server):
    calls, _ = fake_server
    cc.ComfyClient("http://fake:8188").run_inpaint(
        np.zeros((64, 64, 3), np.uint8), np.full((64, 64), 255, np.uint8),
        mode="generative", denoise=0.3, prompt="oak floor")
    wf = [c for c in calls["post"] if c[0].endswith("/prompt")][0][1]["json"]["prompt"]
    assert wf[cc.find_node(wf, "SAMPLER")]["inputs"]["denoise"] == 1.0
    assert wf[cc.find_node(wf, "POSITIVE")]["inputs"]["text"] == "oak floor"


def test_execution_error_raises(monkeypatch):
    client = cc.ComfyClient("http://fake:8188")
    ws = FakeWS([json.dumps({"type": "execution_error", "data": {
        "prompt_id": "p", "node_type": "CheckpointLoaderSimple",
        "exception_message": "Could not detect model type"}})])
    with pytest.raises(cc.ComfyError, match="Could not detect model type"):
        client.wait("p", ws)


def test_retry_with_backoff_then_success(monkeypatch):
    attempts = {"n": 0}
    sleeps = []
    monkeypatch.setattr(cc.time, "sleep", lambda s: sleeps.append(s))

    def flaky(url, **kw):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise requests.ConnectionError("refused")
        return FakeResp(js={"ok": 1})
    monkeypatch.setattr(cc.requests, "get", flaky)
    assert cc.ComfyClient("http://fake")._get("/system_stats").json() == {"ok": 1}
    assert sleeps == [0.5, 1.0]                                # exponential backoff


def test_retry_gives_up(monkeypatch):
    monkeypatch.setattr(cc.time, "sleep", lambda s: None)

    def down(url, **kw):
        raise requests.ConnectionError("refused")
    monkeypatch.setattr(cc.requests, "get", down)
    with pytest.raises(ConnectionError, match="unreachable after 4"):
        cc.ComfyClient("http://fake")._get("/system_stats")


def test_validation_error_400(monkeypatch):
    monkeypatch.setattr(cc.requests, "post",
                        lambda url, **kw: FakeResp(400, js={"error": "bad", "node_errors": {}}))
    with pytest.raises(cc.ComfyError, match="rejected"):
        cc.ComfyClient("http://fake").queue_prompt({})
