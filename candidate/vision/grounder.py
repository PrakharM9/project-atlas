"""
Pluggable, asynchronous plain-English grounding ("where is <description>?").

The frame loop never waits on this module: ``AsyncGrounder.submit()`` hands a
frame to a single background worker thread and returns immediately; finished
answers are collected with ``poll()``.

Backends (chosen automatically, or via ``--grounder``):
  api    VisionGrounder — OpenAI-compatible chat/completions or Gemini
         generateContent REST, configured ONLY through environment variables
         (or candidate/vision/.env):
             VISION_API_URL   full endpoint URL
             VISION_API_KEY   secret key (never commit it)
             VISION_MODEL     model name
             VISION_API_FORMAT  optional: "openai" | "gemini" (inferred from URL)
  color  LocalColorGrounder — offline: finds the largest blob of a colour word in
         the prompt ("the red mug") with HSV thresholds. Good for webcam demos.
  mock   MockGrounder — offline: replays answers from a JSON file
         (e.g. a response pasted from a web chat) or a Python callable (tests).
  manual ManualGrounder — offline: a fixed --init-bbox given on the command line.

Every backend returns a Grounding(found, bbox_norm [x0, y0, x1, y1] in 0..1, ...).
"""

from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent

GROUNDING_PROMPT = """You are a precise visual grounding system.
Find the single object in the image that best matches this description:
"{description}"

Reply with ONLY a JSON object, no prose, no markdown:
{{"found": true|false, "bbox": [x_min, y_min, x_max, y_max], "confidence": 0.0-1.0, "label": "short name"}}

Rules:
- bbox coordinates are integers normalised to 0-1000 relative to image width/height
  (0,0 = top-left corner, 1000,1000 = bottom-right corner).
- The box must tightly enclose only the described object.
- If no object matches the description, reply {{"found": false, "bbox": null, "confidence": 0.0, "label": ""}}.
  Do not guess."""


@dataclass
class Grounding:
    found: bool
    bbox_norm: list | None = None      # [x0, y0, x1, y1] in 0..1
    confidence: float = 0.0
    label: str = ""
    source: str = ""
    frame_ts_ms: float = 0.0           # timestamp of the frame that was grounded
    latency_ms: float = 0.0
    error: str | None = None
    raw: str | None = field(default=None, repr=False)

    def bbox_px(self, width, height):
        if not self.found or not self.bbox_norm:
            return None
        x0, y0, x1, y1 = self.bbox_norm
        x0, x1 = sorted((max(0.0, min(1.0, x0)), max(0.0, min(1.0, x1))))
        y0, y1 = sorted((max(0.0, min(1.0, y0)), max(0.0, min(1.0, y1))))
        return [x0 * width, y0 * height, (x1 - x0) * width, (y1 - y0) * height]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def load_env(path: Path = HERE / ".env"):
    """Minimal .env loader (KEY=VALUE lines). Real environment variables win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def parse_grounding_json(text: str) -> dict:
    """Extract the first JSON object from a model reply (tolerates ```json fences / prose)."""
    if text is None:
        raise ValueError("empty reply")
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    start = cleaned.find("{")
    if start < 0:
        raise ValueError(f"no JSON object in reply: {text[:120]!r}")
    depth = 0
    for i in range(start, len(cleaned)):
        if cleaned[i] == "{":
            depth += 1
        elif cleaned[i] == "}":
            depth -= 1
            if depth == 0:
                return json.loads(cleaned[start:i + 1])
    raise ValueError("unterminated JSON object in reply")


def grounding_from_dict(d: dict, source: str) -> Grounding:
    """Normalise {"found", "bbox"|"box_2d", "confidence", "label"} into a Grounding."""
    found = bool(d.get("found", d.get("bbox") is not None or d.get("box_2d") is not None))
    box = d.get("bbox")
    if box is None and d.get("box_2d") is not None:  # Gemini native order [ymin, xmin, ymax, xmax]
        y0, x0, y1, x1 = d["box_2d"]
        box = [x0, y0, x1, y1]
    norm = None
    if found and box is not None and len(box) == 4:
        vals = [float(v) for v in box]
        scale = 1000.0 if max(vals) > 1.5 else 1.0
        norm = [v / scale for v in vals]
        if norm[2] - norm[0] <= 0 or norm[3] - norm[1] <= 0:
            found, norm = False, None
    else:
        found = False
    return Grounding(found=found, bbox_norm=norm, confidence=float(d.get("confidence") or 0.0),
                     label=str(d.get("label") or ""), source=source)


# ---------------------------------------------------------------------------
# Backends (synchronous; AsyncGrounder runs them off the frame loop)
# ---------------------------------------------------------------------------

class VisionGrounder:
    """OpenAI-compatible or Gemini REST VLM, configured from environment variables."""

    name = "api"

    def __init__(self, url=None, key=None, model=None, fmt=None, timeout_s=20.0, max_side=768):
        load_env()
        self.url = url or os.environ.get("VISION_API_URL", "")
        self.key = key or os.environ.get("VISION_API_KEY", "")
        self.model = model or os.environ.get("VISION_MODEL", "")
        fmt = fmt or os.environ.get("VISION_API_FORMAT", "")
        self.fmt = (fmt or ("gemini" if "generativelanguage" in self.url else "openai")).lower()
        self.timeout_s = timeout_s
        self.max_side = max_side
        if not (self.url and self.key and self.model):
            raise RuntimeError("VisionGrounder needs VISION_API_URL, VISION_API_KEY and VISION_MODEL "
                               "(environment or candidate/vision/.env).")

    @staticmethod
    def available():
        load_env()
        return all(os.environ.get(k) for k in ("VISION_API_URL", "VISION_API_KEY", "VISION_MODEL"))

    def _jpeg_b64(self, frame):
        h, w = frame.shape[:2]
        s = min(1.0, self.max_side / max(h, w))
        img = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def _request(self):
        if self.fmt == "gemini":
            headers = {"Content-Type": "application/json", "x-goog-api-key": self.key}
            url = self.url
            if "{model}" in url:
                url = url.replace("{model}", self.model)
            return url, headers
        return self.url, {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"}

    def ground(self, frame, description, frame_ts_ms=0.0) -> Grounding:
        prompt = GROUNDING_PROMPT.format(description=description)
        img = self._jpeg_b64(frame)
        if self.fmt == "gemini":
            body = {
                "contents": [{"parts": [{"text": prompt}, {"inline_data": {"mime_type": "image/jpeg", "data": img}}]}],
                "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
            }
        else:
            body = {
                "model": self.model,
                "temperature": 0,
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img}"}},
                ]}],
            }
        url, headers = self._request()
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            raise RuntimeError(f"HTTP {e.code}: {detail}") from None
        if self.fmt == "gemini":
            text = payload["candidates"][0]["content"]["parts"][0]["text"]
        else:
            text = payload["choices"][0]["message"]["content"]
            if isinstance(text, list):  # some providers return content parts
                text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
        g = grounding_from_dict(parse_grounding_json(text), source=f"api:{self.model}")
        g.raw = text
        return g


COLOR_RANGES = {  # HSV (OpenCV: H 0-179). Each colour may need two hue bands.
    "red": [((0, 90, 60), (10, 255, 255)), ((170, 90, 60), (179, 255, 255))],
    "orange": [((10, 100, 80), (22, 255, 255))],
    "yellow": [((22, 90, 90), (35, 255, 255))],
    "green": [((36, 70, 50), (85, 255, 255))],
    "cyan": [((86, 70, 60), (100, 255, 255))],
    "blue": [((100, 90, 50), (130, 255, 255))],
    "purple": [((130, 60, 50), (160, 255, 255))],
    "pink": [((160, 50, 90), (172, 255, 255))],
    "white": [((0, 0, 200), (179, 40, 255))],
    "black": [((0, 0, 0), (179, 255, 45))],
}


class LocalColorGrounder:
    """Offline grounding by colour word: largest blob of the named colour."""

    name = "color"

    def __init__(self, min_area_frac=0.002):
        self.min_area_frac = min_area_frac

    @staticmethod
    def color_in(description):
        words = re.findall(r"[a-z]+", description.lower())
        for w in words:
            if w in COLOR_RANGES:
                return w
        return None

    def ground(self, frame, description, frame_ts_ms=0.0) -> Grounding:
        color = self.color_in(description)
        if color is None:
            return Grounding(False, source="color", error="no colour word in prompt")
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = np.zeros(frame.shape[:2], np.uint8)
        for lo, hi in COLOR_RANGES[color]:
            mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        h, w = mask.shape
        if n <= 1:
            return Grounding(False, source="color", label=color)
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[i, cv2.CC_STAT_AREA] < self.min_area_frac * h * w:
            return Grounding(False, source="color", label=color)
        x, y, bw, bh = stats[i, :4]
        return Grounding(True, [x / w, y / h, (x + bw) / w, (y + bh) / h], confidence=0.6,
                         label=f"{color} blob", source="color")


class MockGrounder:
    """Offline grounding from a JSON file or a callable.

    JSON file formats accepted:
      {"found": true, "bbox": [x0, y0, x1, y1]}              -> same answer for every frame
      [{"t_ms": 0, "found": true, "bbox": [...]}, ...]       -> answer with the nearest earlier t_ms
    bbox may be 0-1000 or 0-1 normalised (same as the API prompt).
    """

    name = "mock"

    def __init__(self, source, latency_s=0.0):
        self.latency_s = latency_s
        if callable(source):
            self.fn = source
        else:
            data = json.loads(Path(source).read_text(encoding="utf-8"))
            items = data if isinstance(data, list) else [dict(data, t_ms=0)]
            items = sorted(items, key=lambda d: d.get("t_ms", 0))

            def fn(frame, description, ts):
                pick = items[0]
                for it in items:
                    if it.get("t_ms", 0) <= ts:
                        pick = it
                return pick

            self.fn = fn

    def ground(self, frame, description, frame_ts_ms=0.0) -> Grounding:
        if self.latency_s:
            time.sleep(self.latency_s)  # emulate a slow VLM round trip
        d = self.fn(frame, description, frame_ts_ms)
        return d if isinstance(d, Grounding) else grounding_from_dict(d, source="mock")


class ManualGrounder:
    """Fixed bbox from the command line: --init-bbox x,y,w,h (pixels of the input frame)."""

    name = "manual"

    def __init__(self, bbox_xywh, frame_size):
        x, y, w, h = bbox_xywh
        W, H = frame_size
        self.norm = [x / W, y / H, (x + w) / W, (y + h) / H]
        self.used = False

    def ground(self, frame, description, frame_ts_ms=0.0) -> Grounding:
        if self.used:  # only meaningful for the first frame
            return Grounding(False, source="manual", error="manual bbox already used")
        self.used = True
        return Grounding(True, list(self.norm), confidence=1.0, label="manual", source="manual")


# ---------------------------------------------------------------------------
# Async wrapper
# ---------------------------------------------------------------------------

class AsyncGrounder:
    """Runs any backend on one background thread; never blocks the caller."""

    def __init__(self, backend):
        self.backend = backend
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="grounder")
        self.future = None
        self.lock = threading.Lock()
        self.last_error = None
        self.requests = 0

    @property
    def busy(self):
        return self.future is not None and not self.future.done()

    def submit(self, frame, description, frame_ts_ms):
        """Queue a grounding request unless one is already in flight. Returns True if queued."""
        with self.lock:
            if self.busy:
                return False
            snapshot = frame.copy()
            self.requests += 1

            def job():
                t0 = time.perf_counter()
                try:
                    g = self.backend.ground(snapshot, description, frame_ts_ms)
                except Exception as e:  # network errors, bad JSON, ... never crash the loop
                    g = Grounding(False, source=getattr(self.backend, "name", "?"), error=str(e))
                g.frame_ts_ms = frame_ts_ms
                g.latency_ms = (time.perf_counter() - t0) * 1000.0
                return g

            self.future = self.pool.submit(job)
            return True

    def poll(self):
        """Return a finished Grounding (once) or None."""
        with self.lock:
            if self.future is None or not self.future.done():
                return None
            g = self.future.result()
            self.future = None
            if g.error:
                self.last_error = g.error
            return g

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)


def make_backend(kind, *, mock_file=None, init_bbox=None, frame_size=None, description=""):
    """Pick a backend. kind: auto | api | color | mock | manual."""
    if kind == "auto":
        if init_bbox:
            kind = "manual"
        elif mock_file:
            kind = "mock"
        elif VisionGrounder.available():
            kind = "api"
        elif LocalColorGrounder.color_in(description):
            kind = "color"
        else:
            raise RuntimeError("No grounding backend available: set VISION_API_URL/KEY/MODEL, "
                               "use a colour word in --prompt, or pass --mock-grounding / --init-bbox.")
    if kind == "api":
        return VisionGrounder()
    if kind == "color":
        return LocalColorGrounder()
    if kind == "mock":
        if not mock_file:
            raise RuntimeError("--grounder mock needs --mock-grounding <file.json>")
        return MockGrounder(mock_file)
    if kind == "manual":
        if not init_bbox or not frame_size:
            raise RuntimeError("--grounder manual needs --init-bbox x,y,w,h")
        return ManualGrounder(init_bbox, frame_size)
    raise ValueError(f"unknown grounder {kind!r}")
