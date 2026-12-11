"""
Verification & FPS benchmark for the Level 3 vision pipeline (offline, no API key).

    python test_and_benchmark.py            # all checks, writes out/ artifacts
    python test_and_benchmark.py --quick    # geometry + benchmark only (skips the ~11 s end-to-end run)

Checks:
  1. Mask geometry on synthetic rotated rectangles vs. exact ground truth
     (centroid, area, orientation angle) + mask cleaning (noise, holes, distractor blob).
  2. End-to-end on a generated 640x480 clip with a textured background, distractors,
     a moving/rotating target and a 1 s absence: verifies no hallucinated mask while
     absent (area_px == 0), the LOST -> REACQUIRING -> TRACKING sequence on re-entry,
     and centroid/orientation accuracy while tracking. Grounding comes from an
     asynchronous mock VLM with 300 ms latency, paced in real time, so the frame loop
     must keep running while the "VLM" thinks.
  3. Sustained CPU benchmark: average / p95 per-frame latency at 640x480 and for
     1280x960 input (downscaled to 640 working width). Requires >= 15 FPS (p95 <= 66.7 ms).
Exit code 0 only if every check passes.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from grounder import Grounding, LocalColorGrounder, MockGrounder
from runner import VisionPipeline, draw_overlay
from segmenter_tracker import LOST, REACQUIRING, TRACKING, clean_mask, mask_geometry

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
RESULTS = []


def check(name, ok, detail):
    RESULTS.append({"check": name, "passed": bool(ok), "detail": detail})
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return ok


def rotated_rect_points(cx, cy, w, h, angle_deg_ccw):
    """Corners of a w x h rectangle centred at (cx, cy), rotated CCW on screen."""
    a = math.radians(angle_deg_ccw)
    ux, uy = math.cos(a), -math.sin(a)        # major axis direction in image coords (y down)
    vx, vy = math.sin(a), math.cos(a)         # perpendicular
    pts = []
    for su, sv in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        pts.append((cx + su * w / 2 * ux + sv * h / 2 * vx, cy + su * w / 2 * uy + sv * h / 2 * vy))
    return np.array(pts)


def angle_diff(a, b):
    d = (a - b) % 180.0
    return min(d, 180.0 - d)


# ---------------------------------------------------------------------------
# 1. Geometry unit tests
# ---------------------------------------------------------------------------

def test_geometry():
    print("\n1) Mask geometry vs. exact ground truth")
    ok_all = True
    yy, xx = np.mgrid[0:600, 0:800].astype(np.float64)
    for angle in (-75.0, -30.0, 0.0, 20.0, 45.0, 60.0, 89.0):
        cx, cy, w, h = 400.37, 300.81, 240.0, 80.0
        # Exact rasterisation: a pixel is "object" iff its centre lies inside the rectangle.
        a = math.radians(angle)
        u = (xx - cx) * math.cos(a) - (yy - cy) * math.sin(a)   # along the major axis (screen CCW)
        v = (xx - cx) * math.sin(a) + (yy - cy) * math.cos(a)
        m = ((np.abs(u) <= w / 2) & (np.abs(v) <= h / 2)).astype(np.uint8)
        g = mask_geometry(m)
        dc = math.hypot(g["centroid"][0] - cx, g["centroid"][1] - cy)
        da = abs(g["area_px"] - w * h) / (w * h)
        dth = angle_diff(g["orientation_deg"], angle)
        # centroid: half-pixel quantisation bound (grid-aligned edges); area 0.5%; angle 0.1 deg
        ok = dc < 0.5 and da < 0.005 and dth < 0.1
        ok_all &= check(f"rotated rect {angle:+.0f} deg", ok,
                        f"centroid err {dc:.3f}px, area err {da * 100:.2f}%, angle {g['orientation_deg']:.2f} (err {dth:.3f} deg)")

    # Mask cleaning: speckle noise + holes + a separate distractor blob.
    rng = np.random.default_rng(7)
    m = np.zeros((480, 640), np.uint8)
    true = np.zeros_like(m)
    cv2.ellipse(true, (320, 240), (90, 45), -30, 0, 360, 1, -1)
    m |= true
    m[rng.random(m.shape) < 0.01] = 1                     # salt noise
    holes = (rng.random(m.shape) < 0.02) & (true > 0)
    m[holes] = 0                                           # pepper holes inside object
    cv2.circle(m, (560, 80), 18, 1, -1)                    # distractor blob
    c = clean_mask(m, kernel_px=5)
    iou = float(((c > 0) & (true > 0)).sum() / ((c > 0) | (true > 0)).sum())
    n_comp = cv2.connectedComponents(c)[0] - 1
    ok_all &= check("mask cleaning (noise, holes, distractor)", iou > 0.97 and n_comp == 1,
                    f"IoU with clean object {iou:.4f}, components {n_comp}")
    ok_all &= check("empty mask -> no geometry", mask_geometry(np.zeros((10, 10), np.uint8)) is None, "returns None")
    return ok_all


# ---------------------------------------------------------------------------
# Synthetic clip with ground truth
# ---------------------------------------------------------------------------

W, H, FPS, N = 640, 480, 30.0, 165
ABSENT = range(70, 100)  # frames where the target is removed (1 s at 30 fps)


def make_background(rng):
    noise = rng.integers(0, 255, (H // 8, W // 8, 3), dtype=np.uint8)
    bg = cv2.resize(noise, (W, H), interpolation=cv2.INTER_CUBIC)
    bg = cv2.GaussianBlur(bg, (0, 0), 3)
    bg = (0.35 * bg + 0.65 * 120).astype(np.uint8)        # muted, low-saturation texture
    cv2.rectangle(bg, (40, 330), (230, 450), (90, 95, 100), -1)
    cv2.rectangle(bg, (420, 40), (600, 140), (150, 145, 140), -1)
    return bg


def target_state(i):
    """Ground-truth pose of the red box at frame i (None while absent)."""
    if i in ABSENT:
        return None
    t = i / FPS
    if i < ABSENT.start:
        cx, cy = 140 + 70 * t, 240 + 60 * math.sin(1.6 * t)
    else:  # re-enters at a different place and moves the other way
        t2 = (i - ABSENT.stop) / FPS
        cx, cy = 470 - 60 * t2, 170 + 40 * math.sin(2.0 * t2)
    angle = 25.0 * math.sin(1.2 * t)
    return cx, cy, 90.0, 44.0, angle


def render_frame(bg, i, rng):
    f = bg.copy()
    # distractors: a blue disc and an orange-ish square moving around
    bx = int(320 + 200 * math.cos(i / 25.0))
    cv2.circle(f, (bx, 400), 30, (200, 90, 40), -1)
    sx = int(560 - 120 * math.sin(i / 30.0))
    cv2.rectangle(f, (sx - 25, 250), (sx + 25, 300), (40, 200, 60), -1)
    gt = target_state(i)
    if gt is not None:
        cx, cy, w, h, ang = gt
        pts = np.round(rotated_rect_points(cx, cy, w, h, ang) * 16).astype(np.int32)
        cv2.fillPoly(f, [pts], (40, 40, 210), lineType=cv2.LINE_AA, shift=4)
    noise = rng.normal(0, 4, f.shape)
    return np.clip(f.astype(np.float32) + noise, 0, 255).astype(np.uint8), gt


def gt_mask_bbox(gt):
    cx, cy, w, h, ang = gt
    pts = rotated_rect_points(cx, cy, w, h, ang)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    return [max(0, x0) / W, max(0, y0) / H, min(W, x1) / W, min(H, y1) / H]


def make_clip():
    rng = np.random.default_rng(42)
    bg = make_background(rng)
    frames, gts = [], []
    for i in range(N):
        f, gt = render_frame(bg, i, rng)
        frames.append(f)
        gts.append(gt)
    return frames, gts


def oracle_grounder(gts, jitter_px=4.0):
    """Mock VLM: returns the true box (with jitter) for the frame it was asked about."""
    rng = np.random.default_rng(3)

    def fn(frame, description, ts_ms):
        i = int(round(ts_ms * FPS / 1000.0))
        gt = gts[min(max(i, 0), len(gts) - 1)]
        if gt is None:
            return Grounding(False, source="mock-oracle")
        x0, y0, x1, y1 = gt_mask_bbox(gt)
        j = rng.normal(0, jitter_px, 4) / np.array([W, H, W, H])
        return Grounding(True, list(np.array([x0, y0, x1, y1]) + j), confidence=0.9,
                         label="red box", source="mock-oracle")

    return fn


# ---------------------------------------------------------------------------
# 2. End-to-end
# ---------------------------------------------------------------------------

def run_clip(pipe, frames, prompt, paced, writer=None, tracks_path=None):
    results = []
    tracks = open(tracks_path, "w", encoding="utf-8") if tracks_path else None
    wall0 = time.perf_counter()
    loop_fps, t_prev = 0.0, time.perf_counter()
    for i, f in enumerate(frames):
        ts = i * 1000.0 / FPS
        if paced:
            lag = ts / 1000.0 - (time.perf_counter() - wall0)
            if lag > 0:
                time.sleep(lag)
        res = pipe.process_frame(f, ts, prompt)
        now = time.perf_counter()
        loop_fps = (1.0 / max(1e-6, now - t_prev)) if not loop_fps else 0.9 * loop_fps + 0.1 / max(1e-6, now - t_prev)
        t_prev = now
        results.append(res)
        if tracks:
            tracks.write(json.dumps(res) + "\n")
        if writer is not None:
            writer.write(draw_overlay(f, res, pipe.last_mask, pipe.last_contour, prompt, loop_fps))
    if tracks:
        tracks.close()
    return results


def evaluate_track(results, gts, label):
    ok_all = True
    abs_frames = [r for r in results if r["frame_idx"] in ABSENT and r["frame_idx"] >= ABSENT.start + 4]
    halluc = [r["frame_idx"] for r in abs_frames if r["area_px"] > 0 or r["status"] != LOST]
    ok_all &= check(f"{label}: no hallucinated mask while absent", not halluc,
                    f"{len(abs_frames)} absent frames checked, offending frames {halluc[:5]}")

    seq = [r["status"] for r in results]
    after = seq[ABSENT.start:]
    try:
        i_lost = after.index(LOST)
        i_re = after.index(REACQUIRING, i_lost)
        i_tr = after.index(TRACKING, i_re)
        reacq_frame = ABSENT.start + i_tr
        ok = True
    except ValueError:
        ok, reacq_frame = False, None
    ok_all &= check(f"{label}: LOST -> REACQUIRING -> TRACKING after re-entry", ok,
                    f"re-acquired (TRACKING) at frame {reacq_frame} (object re-enters at {ABSENT.stop})")

    errs, aerrs = [], []
    for r in results:
        gt = gts[r["frame_idx"]]
        if r["status"] == TRACKING and gt is not None:
            errs.append(math.hypot(r["centroid_px"][0] - gt[0], r["centroid_px"][1] - gt[1]))
            aerrs.append(angle_diff(r["orientation_deg"], gt[4]))
    tracked_frac = sum(1 for r in results if r["status"] == TRACKING) / max(1, sum(g is not None for g in gts))
    med_c = float(np.median(errs)) if errs else float("inf")
    p95_c = float(np.percentile(errs, 95)) if errs else float("inf")
    med_a = float(np.median(aerrs)) if aerrs else float("inf")
    ok_all &= check(f"{label}: localisation accuracy while TRACKING", med_c < 3.0 and p95_c < 8.0 and med_a < 4.0,
                    f"centroid err median {med_c:.2f}px / p95 {p95_c:.2f}px, orientation err median {med_a:.2f} deg, "
                    f"tracked {tracked_frac * 100:.0f}% of visible frames")
    return ok_all


def test_end_to_end(frames, gts, paced=True):
    print("\n2) End-to-end (async mock VLM, 300 ms latency" + (", real-time paced)" if paced else ", unpaced)"))
    OUT.mkdir(exist_ok=True)
    writer = cv2.VideoWriter(str(OUT / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    pipe = VisionPipeline(MockGrounder(oracle_grounder(gts), latency_s=0.3), work_width=640)
    t0 = time.perf_counter()
    res = run_clip(pipe, frames, "the red box", paced, writer, OUT / "tracks.jsonl")
    writer.release()
    pipe.close()
    wall = time.perf_counter() - t0
    ok = evaluate_track(res, gts, "mock-VLM")
    # The loop must never have waited on the 300 ms "VLM".
    worst = max(r["latency_ms"] for r in res)
    ok &= check("mock-VLM: frame loop never blocked by grounding", worst < 150.0,
                f"worst single-frame latency {worst:.1f} ms vs 300 ms grounding latency; "
                f"{pipe.grounder.requests} grounding requests in {wall:.1f}s")
    (OUT / "events_mock.json").write_text(json.dumps(pipe.events, indent=2), encoding="utf-8")

    print("\n   ...and with the offline colour grounder (no mock oracle)")
    pipe2 = VisionPipeline(LocalColorGrounder(), work_width=640)
    res2 = run_clip(pipe2, frames, "the red box", paced)
    pipe2.close()
    ok &= evaluate_track(res2, gts, "colour-grounder")

    # Regression: the same clip after MPEG-4 compression (decoded from out/sample_input.mp4).
    # Compression creates small reddish artefacts in the background; while the target is
    # absent these must not be re-grounded as the object.
    print("\n   ...and on the compressed sample_input.mp4 (colour grounder)")
    cap = cv2.VideoCapture(str(OUT / "sample_input.mp4"))
    decoded = []
    while True:
        ok_read, f = cap.read()
        if not ok_read:
            break
        decoded.append(f)
    cap.release()
    pipe3 = VisionPipeline(LocalColorGrounder(), work_width=640)
    res3 = run_clip(pipe3, decoded, "the red box", paced)
    pipe3.close()
    ok &= evaluate_track(res3, gts[:len(decoded)], "compressed-video")
    return ok


# ---------------------------------------------------------------------------
# 3. Benchmark
# ---------------------------------------------------------------------------

def bench(frames, label, scale=1.0, repeats=2):
    src = frames if scale == 1.0 else [cv2.resize(f, None, fx=scale, fy=scale) for f in frames]
    pipe = VisionPipeline(LocalColorGrounder(), work_width=640)
    # Warm-up: let the async grounder seed the tracker so we time real tracking work.
    t_end = time.perf_counter() + 3.0
    while pipe.tracker.status != TRACKING and time.perf_counter() < t_end:
        pipe.process_frame(src[0], 0.0, "the red box")
        time.sleep(0.005)
    lats = []
    for rep in range(repeats):
        for i, f in enumerate(src):
            res = pipe.process_frame(f, 100.0 + (rep * len(src) + i) * 1000.0 / FPS, "the red box")
            lats.append(res["latency_ms"])
    pipe.close()
    lat = np.array(lats[10:])  # skip warm-up
    stats = {
        "input": f"{src[0].shape[1]}x{src[0].shape[0]}",
        "frames": int(lat.size),
        "avg_ms": round(float(lat.mean()), 3),
        "p95_ms": round(float(np.percentile(lat, 95)), 3),
        "max_ms": round(float(lat.max()), 3),
        "fps_avg": round(1000.0 / float(lat.mean()), 1),
        "fps_p95": round(1000.0 / float(np.percentile(lat, 95)), 1),
    }
    check(f"benchmark {label} >= 15 FPS (p95)", stats["fps_p95"] >= 15.0,
          f"avg {stats['avg_ms']} ms ({stats['fps_avg']} FPS), p95 {stats['p95_ms']} ms ({stats['fps_p95']} FPS), "
          f"max {stats['max_ms']} ms over {stats['frames']} frames")
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="skip the ~11 s real-time end-to-end section (geometry + benchmark only)")
    args = ap.parse_args(argv)
    print(f"OpenCV {cv2.__version__}, NumPy {np.__version__}, threads={cv2.getNumThreads()}")

    test_geometry()
    frames, gts = make_clip()
    OUT.mkdir(exist_ok=True)
    vw = cv2.VideoWriter(str(OUT / "sample_input.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for f in frames:
        vw.write(f)
    vw.release()
    if args.quick:
        print("\n2) End-to-end skipped (--quick)")
    else:
        test_end_to_end(frames, gts, paced=True)

    print("\n3) Sustained CPU benchmark")
    b1 = bench(frames, "640x480")
    b2 = bench(frames, "1280x960 input", scale=1280 / 640)

    passed = all(r["passed"] for r in RESULTS)
    report = {"passed": passed, "checks": RESULTS, "benchmark": [b1, b2],
              "opencv": cv2.__version__, "numpy": np.__version__}
    (OUT / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n{'ALL CHECKS PASSED' if passed else 'SOME CHECKS FAILED'} "
          f"({sum(r['passed'] for r in RESULTS)}/{len(RESULTS)}) — report: {OUT / 'benchmark.json'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
