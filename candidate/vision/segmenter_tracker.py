"""
Fast local segmentation, mask propagation, mask cleaning and spatial geometry.

Everything here is CPU-only OpenCV/NumPy and runs every frame. The slow,
plain-English grounding lives in grounder.py and only *seeds* or *corrects*
this tracker; every per-frame mask and every metric is computed here from the
binary segmentation mask itself.

Per-frame loop (MaskTracker.update):
  1. Colour-likelihood map p(object | pixel) from an HSV histogram model
     (foreground histogram of the mask vs. background histogram of the frame).
  2. Threshold inside a motion-predicted search window (or the whole frame at
     reduced resolution while LOST).
  3. clean_mask(): morphological open/close + best connected component + hole fill.
  4. Temporal validation: reject area spikes, impossible jumps ("teleports")
     and low-confidence masks.
  5. State machine TRACKING -> REACQUIRING (area 0, short grace) -> LOST (area 0);
     a new candidate is REACQUIRING until confirmed, then TRACKING.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

TRACKING = "TRACKING"
REACQUIRING = "REACQUIRING"
LOST = "LOST"


# ---------------------------------------------------------------------------
# Mask cleaning & geometry (pure functions, unit-tested)
# ---------------------------------------------------------------------------

def clean_mask(mask, kernel_px=5, prefer_point=None, min_area_px=30):
    """Denoise a binary mask and keep the single best connected component.

    - morphological OPEN removes speckle, CLOSE bridges small gaps;
    - the kept component is the largest one, or (if ``prefer_point`` is given)
      the one with the best area/distance trade-off to that point;
    - interior holes of the kept component are filled.
    Returns a uint8 mask with values {0, 1}.
    """
    m = (np.asarray(mask) > 0).astype(np.uint8)
    k = max(1, int(kernel_px) | 1)  # odd size
    if k > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)

    n, labels, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
    best, best_score = 0, -1.0
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area_px:
            continue
        if prefer_point is None:
            score = float(area)
        else:
            d = math.hypot(cents[i][0] - prefer_point[0], cents[i][1] - prefer_point[1])
            score = area / (1.0 + (d / math.sqrt(area)) ** 2)
        if score > best_score:
            best, best_score = i, score
    out = np.zeros_like(m)
    if best == 0:
        return out
    comp = (labels == best).astype(np.uint8)
    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, 1, thickness=cv2.FILLED)  # fills holes
    return out


def mask_geometry(mask):
    """Spatial geometry computed directly from a binary mask.

    Returns None for an empty mask, else a dict with:
      area_px, centroid (cx, cy), bbox [x, y, w, h] (tight, axis-aligned),
      orientation_deg — principal-axis angle from image moments, measured
        counter-clockwise from the image +x axis as seen on screen (y up),
        in (-90, 90],
      elongation (major/minor axis ratio), obb (min-area rect: center, size,
        angle, 4 corner points), contour (largest external contour).
    """
    m = (np.asarray(mask) > 0).astype(np.uint8)
    mom = cv2.moments(m, binaryImage=True)
    area = mom["m00"]
    if area <= 0:
        return None
    cx, cy = mom["m10"] / area, mom["m01"] / area
    mu20, mu02, mu11 = mom["mu20"] / area, mom["mu02"] / area, mom["mu11"] / area
    # Principal axis in image coordinates (y down), then flip to screen-CCW.
    theta_img = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
    orientation = -math.degrees(theta_img)
    if orientation <= -90.0:
        orientation += 180.0
    elif orientation > 90.0:
        orientation -= 180.0
    common = math.sqrt(max(0.0, ((mu20 - mu02) / 2.0) ** 2 + mu11 ** 2))
    lam1 = (mu20 + mu02) / 2.0 + common
    lam2 = max(1e-9, (mu20 + mu02) / 2.0 - common)
    x, y, w, h = cv2.boundingRect(m)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    (ocx, ocy), (ow, oh), oang = cv2.minAreaRect(contour)
    box = cv2.boxPoints(((ocx, ocy), (ow, oh), oang))
    return {
        "area_px": float(area),
        "centroid": (cx, cy),
        "bbox": [int(x), int(y), int(w), int(h)],
        "orientation_deg": orientation,
        "elongation": math.sqrt(lam1 / lam2),
        "obb": {"center": [ocx, ocy], "size": [ow, oh], "angle_deg": oang, "points": box.tolist()},
        "contour": contour,
    }


def bbox_iou(a, b):
    """IoU of two [x, y, w, h] boxes."""
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# Appearance model: HSV histogram likelihood ratio
# ---------------------------------------------------------------------------

H_BINS, S_BINS, V_BINS = 18, 8, 8


def _bin_index(hsv):
    h = (hsv[..., 0].astype(np.uint16) * H_BINS) // 180
    s = (hsv[..., 1].astype(np.uint16) * S_BINS) // 256
    v = (hsv[..., 2].astype(np.uint16) * V_BINS) // 256
    return (h * S_BINS + s) * V_BINS + v


class AppearanceModel:
    """p(object | colour) from foreground vs. background HSV histograms."""

    def __init__(self):
        self.fg = None
        self.bg = None
        self.lut = None

    @staticmethod
    def _hist(idx, sel):
        vals = idx[sel > 0] if sel is not None else idx.ravel()
        return np.bincount(vals.ravel(), minlength=H_BINS * S_BINS * V_BINS).astype(np.float64)

    def fit(self, hsv, fg_mask, bg_mask):
        idx = _bin_index(hsv)
        fg = self._hist(idx, fg_mask)
        bg = self._hist(idx, bg_mask)
        self.fg = fg / max(1.0, fg.sum())
        self.bg = bg / max(1.0, bg.sum())
        self._rebuild()

    def adapt(self, hsv, fg_mask, rate=0.04):
        """Slowly blend in the current object colours (lighting drift)."""
        if self.fg is None:
            return
        fg = self._hist(_bin_index(hsv), fg_mask)
        if fg.sum() < 20:
            return
        self.fg = (1 - rate) * self.fg + rate * fg / fg.sum()
        self._rebuild()

    def _rebuild(self):
        eps = 1e-4
        self.lut = (self.fg + eps) / (self.fg + self.bg + 2 * eps)
        self.lut = self.lut.astype(np.float32)

    def prob(self, hsv):
        return self.lut[_bin_index(hsv)]


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------

@dataclass
class TrackerConfig:
    prob_threshold: float = 0.6        # p(object|colour) to count as object pixel
    min_mask_conf: float = 0.65        # mean probability inside accepted mask
    reacq_mask_conf: float = 0.72      # stricter when searching globally
    area_ratio_range: tuple = (0.4, 2.5)
    max_jump_factor: float = 2.5       # max centroid jump, in object "radii", beyond prediction
    min_jump_px: float = 25.0
    search_expand: float = 1.0         # search window = bbox grown by this * size on each side
    grace_frames: int = 3              # frames of REACQUIRING (area 0) before declaring LOST
    confirm_frames: int = 3            # consecutive consistent candidates to return to TRACKING
    min_area_px: int = 60
    global_search_scale: float = 0.5   # downscale factor for whole-frame search while LOST
    adapt_rate: float = 0.03


@dataclass
class TrackState:
    status: str = LOST
    mask: np.ndarray | None = None
    geom: dict | None = None
    confidence: float = 0.0
    velocity: tuple = (0.0, 0.0)       # px/s at working resolution
    displacement: float = 0.0          # px since previous valid mask
    event: str = ""


class MaskTracker:
    """Colour-likelihood mask propagation with temporal validation."""

    def __init__(self, config: TrackerConfig | None = None):
        self.cfg = config or TrackerConfig()
        self.model = AppearanceModel()
        self.ref_area = None
        self.last_geom = None
        self.last_ts = None
        self.velocity = (0.0, 0.0)
        self.misses = 0
        self.confirm = 0
        self.status = LOST
        self.history = deque(maxlen=240)  # (timestamp_ms, bbox) for grounding sync checks

    @property
    def initialized(self):
        return self.model.lut is not None

    # -- seeding from a grounding box ---------------------------------------
    def init_from_box(self, frame_bgr, box, ts_ms):
        """Segment the object inside a grounding box with GrabCut and fit the colour model.

        ``box`` is [x, y, w, h] at working resolution. Returns the seed mask or None.
        """
        H, W = frame_bgr.shape[:2]
        x, y, w, h = [int(round(v)) for v in box]
        x, y = max(0, x), max(0, y)
        w, h = min(W - x, w), min(H - y, h)
        if w < 6 or h < 6:
            return None
        # GrabCut on an ROI around the box, downscaled so it stays ~20-40 ms.
        pad_x, pad_y = int(0.25 * w) + 4, int(0.25 * h) + 4
        rx0, ry0 = max(0, x - pad_x), max(0, y - pad_y)
        rx1, ry1 = min(W, x + w + pad_x), min(H, y + h + pad_y)
        roi = frame_bgr[ry0:ry1, rx0:rx1]
        s = min(1.0, 160.0 / max(roi.shape[:2]))
        small = cv2.resize(roi, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else roi.copy()
        rect = (int((x - rx0) * s), int((y - ry0) * s), max(2, int(w * s)), max(2, int(h * s)))
        gc = np.zeros(small.shape[:2], np.uint8)
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(small, gc, rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
            seed_small = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
        except cv2.error:
            seed_small = np.zeros(small.shape[:2], np.uint8)
        seed_roi = cv2.resize(seed_small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
        seed = np.zeros((H, W), np.uint8)
        seed[ry0:ry1, rx0:rx1] = seed_roi
        seed[:y, :] = 0
        seed[y + h:, :] = 0
        seed[:, :x] = 0
        seed[:, x + w:] = 0
        seed = clean_mask(seed, kernel_px=self._kernel(w * h), prefer_point=(x + w / 2, y + h / 2),
                          min_area_px=self.cfg.min_area_px)
        if seed.sum() < 0.05 * w * h:
            # GrabCut failed (e.g. low contrast): seed colours from the central ellipse only.
            seed = np.zeros((H, W), np.uint8)
            cv2.ellipse(seed, (x + w // 2, y + h // 2), (max(2, w // 3), max(2, h // 3)), 0, 0, 360, 1, -1)

        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        bg = np.ones((H, W), np.uint8)
        bg[max(0, y - 2):y + h + 2, max(0, x - 2):x + w + 2] = 0
        self.model.fit(hsv, seed, bg)

        # The reported mask still comes from the normal likelihood pipeline.
        geom = mask_geometry(seed)
        self.ref_area = geom["area_px"] if geom else float(w * h) * 0.5
        self.last_geom = geom
        self.last_ts = ts_ms
        self.velocity = (0.0, 0.0)
        self.misses = 0
        # A fresh grounding is a candidate: it must be confirmed by the fast loop.
        self.status = REACQUIRING
        self.confirm = 0
        return seed

    def reset(self):
        self.__init__(self.cfg)

    # -- per-frame update ----------------------------------------------------
    def _kernel(self, area):
        return int(np.clip(math.sqrt(max(area, 1)) / 12.0, 3, 9))

    def _predict(self, ts_ms):
        if self.last_geom is None:
            return None
        dt = 0.0 if self.last_ts is None else max(0.0, (ts_ms - self.last_ts) / 1000.0)
        cx, cy = self.last_geom["centroid"]
        return cx + self.velocity[0] * dt, cy + self.velocity[1] * dt

    def _segment_window(self, hsv, x0, y0, x1, y1, prefer):
        prob = self.model.prob(hsv[y0:y1, x0:x1])
        raw = (prob >= self.cfg.prob_threshold).astype(np.uint8)
        k = self._kernel(self.ref_area or 400)
        p = None if prefer is None else (prefer[0] - x0, prefer[1] - y0)
        local = clean_mask(raw, kernel_px=k, prefer_point=p, min_area_px=self.cfg.min_area_px)
        if local.sum() == 0:
            return None, 0.0
        conf = float(prob[local > 0].mean())
        full = np.zeros(hsv.shape[:2], np.uint8)
        full[y0:y1, x0:x1] = local
        return full, conf

    def _global_candidate(self, hsv):
        s = self.cfg.global_search_scale
        small = cv2.resize(hsv, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
        prob = self.model.prob(small)
        raw = (prob >= self.cfg.prob_threshold).astype(np.uint8)
        k = max(3, int(self._kernel((self.ref_area or 400) * s * s)))
        local = clean_mask(raw, kernel_px=k, min_area_px=max(8, int(self.cfg.min_area_px * s * s)))
        if local.sum() == 0:
            return None, 0.0
        conf = float(prob[local > 0].mean())
        H, W = hsv.shape[:2]
        up = cv2.resize(local, (W, H), interpolation=cv2.INTER_NEAREST)
        # Refine at full resolution in a window around the coarse candidate.
        g = mask_geometry(up)
        x, y, w, h = g["bbox"]
        x0, y0 = max(0, x - w // 2), max(0, y - h // 2)
        x1, y1 = min(W, x + w + w // 2), min(H, y + h + h // 2)
        refined, conf2 = self._segment_window(hsv, x0, y0, x1, y1, g["centroid"])
        return (refined, conf2) if refined is not None else (up, conf)

    def _valid(self, geom, conf, pred, ts_ms, strict):
        if geom is None:
            return False, "empty"
        need = self.cfg.reacq_mask_conf if strict else self.cfg.min_mask_conf
        if conf < need:
            return False, f"low-confidence {conf:.2f}"
        if self.ref_area:
            r = geom["area_px"] / self.ref_area
            lo, hi = self.cfg.area_ratio_range
            if not lo <= r <= hi:
                return False, f"area-spike x{r:.2f}"
        if pred is not None and not strict:
            radius = math.sqrt(max(self.ref_area or geom["area_px"], 1.0) / math.pi)
            max_jump = max(self.cfg.min_jump_px, self.cfg.max_jump_factor * radius)
            d = math.hypot(geom["centroid"][0] - pred[0], geom["centroid"][1] - pred[1])
            if d > max_jump:
                return False, f"teleport {d:.0f}px > {max_jump:.0f}px"
        return True, "ok"

    def update(self, frame_bgr, ts_ms):
        """Propagate the mask to a new frame. Returns a TrackState."""
        st = TrackState(status=self.status)
        if not self.initialized:
            st.status = LOST
            return st
        H, W = frame_bgr.shape[:2]
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        pred = self._predict(ts_ms)

        cand, conf, strict = None, 0.0, False
        if self.status in (TRACKING, REACQUIRING) and self.last_geom is not None and pred is not None:
            x, y, w, h = self.last_geom["bbox"]
            e = self.cfg.search_expand
            cx, cy = pred
            x0 = int(max(0, cx - w / 2 - e * w - 8))
            y0 = int(max(0, cy - h / 2 - e * h - 8))
            x1 = int(min(W, cx + w / 2 + e * w + 8))
            y1 = int(min(H, cy + h / 2 + e * h + 8))
            if x1 - x0 > 4 and y1 - y0 > 4:
                cand, conf = self._segment_window(hsv, x0, y0, x1, y1, pred)
        if cand is None and (self.status == LOST or self.misses > 0):
            cand, conf = self._global_candidate(hsv)
            strict = True

        geom = mask_geometry(cand) if cand is not None else None
        ok, why = self._valid(geom, conf, pred, ts_ms, strict)

        if ok:
            if self.last_geom is not None and self.last_ts is not None and ts_ms > self.last_ts:
                dt = (ts_ms - self.last_ts) / 1000.0
                dx = geom["centroid"][0] - self.last_geom["centroid"][0]
                dy = geom["centroid"][1] - self.last_geom["centroid"][1]
                st.displacement = math.hypot(dx, dy)
                if self.misses == 0 and self.status == TRACKING:
                    a = 0.5
                    self.velocity = (a * dx / dt + (1 - a) * self.velocity[0], a * dy / dt + (1 - a) * self.velocity[1])
                else:
                    self.velocity = (0.0, 0.0)
            self.misses = 0
            if self.status == TRACKING:
                self.confirm = self.cfg.confirm_frames
            else:
                self.confirm += 1
            self.status = TRACKING if self.confirm >= self.cfg.confirm_frames else REACQUIRING
            self.ref_area = 0.9 * self.ref_area + 0.1 * geom["area_px"] if self.ref_area else geom["area_px"]
            self.last_geom, self.last_ts = geom, ts_ms
            if self.status == TRACKING and conf > 0.75:
                self.model.adapt(hsv, cand, self.cfg.adapt_rate)
            self.history.append((ts_ms, geom["bbox"]))
            st.mask, st.geom, st.confidence = cand, geom, conf
            st.event = "confirmed" if self.status == TRACKING else f"candidate {self.confirm}/{self.cfg.confirm_frames}"
        else:
            self.misses += 1
            self.confirm = 0
            self.status = REACQUIRING if self.misses <= self.cfg.grace_frames and self.last_geom is not None else LOST
            if self.status == LOST:
                self.velocity = (0.0, 0.0)
            st.event = f"rejected: {why}"
        st.status = self.status
        st.velocity = self.velocity
        return st

    def bbox_at(self, ts_ms, tol_ms=60.0):
        """Tracked bbox closest in time to ``ts_ms`` (used to compare late VLM answers)."""
        best = None
        for t, b in self.history:
            if abs(t - ts_ms) <= tol_ms and (best is None or abs(t - ts_ms) < abs(best[0] - ts_ms)):
                best = (t, b)
        return best[1] if best else None

    def force_lost(self):
        self.status = LOST
        self.misses = self.cfg.grace_frames + 1
        self.confirm = 0
        self.velocity = (0.0, 0.0)
