"""Headless ComfyUI client: drive a saved workflow from Python, no browser.

ComfyUI is a web server (default http://127.0.0.1:8188). The flow for one job:
  1. POST /upload/image     -> put our input images into ComfyUI/input/
  2. POST /prompt           -> queue the workflow (API-format JSON); returns a prompt_id
  3. WebSocket /ws          -> ComfyUI pushes progress messages; the job is finished when
                               we get {"type": "executing", "data": {"node": None, "prompt_id": ours}}
  4. GET /history/{id}      -> which files each output node wrote
  5. GET /view?filename=... -> download the result image bytes

Nodes are found by their _meta.title (e.g. "SAMPLER"), never by numeric node id, so
the workflow can be re-wired in the ComfyUI canvas without breaking this code.
"""
from __future__ import annotations

import copy
import io
import json
import time
import uuid
from functools import wraps
from pathlib import Path

import numpy as np
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORKFLOW = ROOT / "workflows" / "surfaceviz_harmonise_api.json"

DEFAULT_PROMPTS = {
    "harmonise": ("photo of a room interior, realistic floor, natural lighting, soft "
                  "contact shadows, high quality, sharp"),
    "generative": "light oak wooden plank floor, photo of a room interior, natural lighting",
}
NEGATIVE = "blurry, distorted, cartoon, painting, text, watermark, low quality, deformed"


class ComfyError(RuntimeError):
    pass


def retry(times: int = 4, base_delay: float = 0.5,
          exceptions=(requests.ConnectionError, requests.Timeout)):
    """Retry with exponential backoff: 0.5 s, 1 s, 2 s, ... Transient failures (server
    still starting, busy) recover; a real outage raises ConnectionError at the end."""
    def deco(fn):
        @wraps(fn)
        def inner(*a, **kw):
            for attempt in range(times):
                try:
                    return fn(*a, **kw)
                except exceptions as e:
                    if attempt == times - 1:
                        raise ConnectionError(f"ComfyUI unreachable after {times} tries: {e}")
                    time.sleep(base_delay * 2 ** attempt)
        return inner
    return deco


def find_node(workflow: dict, title: str) -> str:
    """Return the node id whose _meta.title == title."""
    hits = [nid for nid, n in workflow.items() if n.get("_meta", {}).get("title") == title]
    if not hits:
        raise KeyError(f"no node titled {title!r} in workflow")
    if len(hits) > 1:
        raise KeyError(f"title {title!r} is not unique: {hits}")
    return hits[0]


def set_input(workflow: dict, title: str, name: str, value):
    workflow[find_node(workflow, title)]["inputs"][name] = value


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _fit(arr: np.ndarray, max_side: int, resample) -> np.ndarray:
    """Resize so the long side <= max_side and both sides are multiples of 8
    (SD's VAE downsamples by 8, so other sizes get cropped/padded)."""
    h, w = arr.shape[:2]
    s = min(1.0, max_side / max(h, w))
    nw, nh = max(8, int(w * s) // 8 * 8), max(8, int(h * s) // 8 * 8)
    if (nw, nh) == (w, h):
        return arr
    return np.asarray(Image.fromarray(arr).resize((nw, nh), resample))


class ComfyClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8188",
                 workflow_path: Path | str = DEFAULT_WORKFLOW, timeout: float = 900):
        self.base = base_url.rstrip("/")
        self.ws_base = self.base.replace("http", "ws", 1)
        self.client_id = str(uuid.uuid4())  # ComfyUI routes WebSocket messages by this id
        self.workflow_path = Path(workflow_path)
        self.timeout = timeout

    # ---------- low-level REST ----------
    @retry()
    def _get(self, path, **params) -> requests.Response:
        r = requests.get(f"{self.base}{path}", params=params, timeout=30)
        r.raise_for_status()
        return r

    @retry()
    def _post(self, path, **kw) -> requests.Response:
        r = requests.post(f"{self.base}{path}", timeout=60, **kw)
        if r.status_code == 400:  # ComfyUI returns validation errors as 400 + JSON
            raise ComfyError(f"ComfyUI rejected request: {r.text[:2000]}")
        r.raise_for_status()
        return r

    def is_alive(self) -> bool:
        try:
            requests.get(f"{self.base}/system_stats", timeout=3).raise_for_status()
            return True
        except requests.RequestException:
            return False

    def upload_image(self, data: bytes, name: str) -> str:
        r = self._post("/upload/image", files={"image": (name, data, "image/png")},
                       data={"overwrite": "true", "type": "input"})
        j = r.json()
        return f"{j['subfolder']}/{j['name']}" if j.get("subfolder") else j["name"]

    def queue_prompt(self, workflow: dict) -> str:
        r = self._post("/prompt", json={"prompt": workflow, "client_id": self.client_id})
        j = r.json()
        if j.get("node_errors"):
            raise ComfyError(f"node errors: {json.dumps(j['node_errors'])[:2000]}")
        return j["prompt_id"]

    def get_history(self, prompt_id: str) -> dict:
        return self._get(f"/history/{prompt_id}").json().get(prompt_id, {})

    def get_image(self, filename: str, subfolder: str = "", folder_type: str = "output") -> bytes:
        return self._get("/view", filename=filename, subfolder=subfolder, type=folder_type).content

    # ---------- waiting ----------
    def _open_ws(self):
        import websocket  # websocket-client
        return websocket.create_connection(f"{self.ws_base}/ws?clientId={self.client_id}",
                                           timeout=self.timeout)

    def wait(self, prompt_id: str, ws) -> None:
        """Block until ComfyUI says our prompt finished. Binary frames are live preview
        images: skipped. Text frames are JSON status messages."""
        deadline = time.time() + self.timeout
        while time.time() < deadline:
            msg = ws.recv()
            if isinstance(msg, (bytes, bytearray)):
                continue
            m = json.loads(msg)
            t, d = m.get("type"), m.get("data", {})
            if d.get("prompt_id") not in (None, prompt_id):
                continue  # someone else's job on a shared server
            if t == "execution_error":
                raise ComfyError(f"execution error in node {d.get('node_type')}: "
                                 f"{d.get('exception_message')}")
            if t == "executing" and d.get("node") is None and d.get("prompt_id") == prompt_id:
                return
        raise TimeoutError(f"prompt {prompt_id} did not finish in {self.timeout}s")

    # ---------- high level ----------
    def load_workflow(self) -> dict:
        return json.loads(self.workflow_path.read_text())

    def run_workflow(self, workflow: dict, output_title: str = "OUTPUT") -> list[bytes]:
        # Open the socket BEFORE queueing, otherwise a fast job can finish before we
        # start listening and we would wait forever for a message we already missed.
        ws = self._open_ws()
        try:
            pid = self.queue_prompt(workflow)
            self.wait(pid, ws)
        finally:
            ws.close()
        hist = self.get_history(pid)
        out_id = find_node(workflow, output_title)
        images = hist.get("outputs", {}).get(out_id, {}).get("images", [])
        if not images:
            raise ComfyError(f"no images from node {output_title} ({out_id}); history: "
                             f"{json.dumps(hist.get('status', {}))[:500]}")
        return [self.get_image(i["filename"], i.get("subfolder", ""), i.get("type", "output"))
                for i in images]

    def run_inpaint(self, image: np.ndarray, mask: np.ndarray, mode: str = "harmonise",
                    denoise: float = 0.35, prompt: str | None = None, seed: int = 42,
                    steps: int = 20, cfg: float = 6.0, controlnet_strength: float = 0.8,
                    grow_px: int = 6, feather_px: int = 8, max_side: int = 768) -> np.ndarray:
        """image: RGB uint8 HxWx3, mask: uint8 HxW (255 = repaint). Returns RGB uint8 at
        the (resized) working resolution; the caller resizes and pastes back."""
        img = _fit(image, max_side, Image.LANCZOS)
        msk = _fit(mask, max_side, Image.NEAREST)
        tag = uuid.uuid4().hex[:8]
        img_name = self.upload_image(_png_bytes(img), f"sv_room_{tag}.png")
        msk_name = self.upload_image(_png_bytes(np.dstack([msk] * 3)), f"sv_mask_{tag}.png")

        wf = copy.deepcopy(self.load_workflow())
        set_input(wf, "ROOM_IMAGE", "image", img_name)
        set_input(wf, "FLOOR_MASK_IMAGE", "image", msk_name)
        set_input(wf, "GROW_FEATHER", "grow_px", grow_px)
        set_input(wf, "GROW_FEATHER", "feather_px", feather_px)
        set_input(wf, "POSITIVE", "text", prompt or DEFAULT_PROMPTS[mode])
        set_input(wf, "NEGATIVE", "text", NEGATIVE)
        set_input(wf, "CONTROLNET_APPLY", "strength", controlnet_strength)
        set_input(wf, "SAMPLER", "seed", int(seed))
        set_input(wf, "SAMPLER", "steps", int(steps))
        set_input(wf, "SAMPLER", "cfg", float(cfg))
        set_input(wf, "SAMPLER", "denoise", 1.0 if mode == "generative" else float(denoise))
        set_input(wf, "OUTPUT", "filename_prefix", f"surfaceviz/{mode}")

        out = self.run_workflow(wf)[0]
        return np.asarray(Image.open(io.BytesIO(out)).convert("RGB"))
