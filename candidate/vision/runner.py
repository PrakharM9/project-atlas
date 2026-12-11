"""
Level 3 entry point: plain-English object segmentation & localisation on video.

    python runner.py --prompt "the red coffee mug" --video clip.mp4
    python runner.py --prompt "the person holding a backpack" --live 0          # webcam 0
    python runner.py --prompt "the silver wrench" --live path/to/frames_dir     # frame directory stream
    python runner.py --prompt "the red mug" --live http://host:8080/video       # HTTP/RTSP stream

Both input modes feed the same core API:

    pipeline = VisionPipeline(grounder_backend)
    result = pipeline.process_frame(frame_bgr, timestamp_ms, "the red mug")

Outputs (default candidate/vision/out/): tracks.jsonl (one JSON object per frame),
annotated.mp4 (overlay), summary.json (latency/FPS/status statistics).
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

from grounder import AsyncGrounder, Grounding, make_backend
from segmenter_tracker import LOST, REACQUIRING, TRACKING, MaskTracker, TrackerConfig, bbox_iou

HERE = Path(__file__).resolve().parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class VisionPipeline:
    """Hybrid pipeline: async VLM grounding + fast per-frame mask tracking."""

    def __init__(self, backend, work_width=640, refresh_s=3.0, lost_retry_s=1.0,
                 tracker_config: TrackerConfig | None = None, absent_votes=2):
        self.grounder = AsyncGrounder(backend)
        self.tracker = MaskTracker(tracker_config)
        self.work_width = work_width
        self.refresh_ms = refresh_s * 1000.0
        self.lost_retry_ms = lost_retry_s * 1000.0
        self.absent_votes_needed = absent_votes
        self.absent_votes = 0
        self.pending_frame = None          # working-res frame that the in-flight request grounds
        self.last_submit_ts = None
        self.last_sync_ts = None           # frame timestamp of the last successful grounding
        self.last_grounding: Grounding | None = None
        self.frame_idx = 0
        self.prev_result_ts = None
        self.events = []
        self.last_mask = None
        self.last_contour = None
        self.known_box_area = None         # bbox area (working px) of the last confirmed object
        self.max_size_change = 4.0         # re-grounding size gate (x smaller / larger)
        self.trust_confidence = 0.8        # groundings at/above this confidence bypass the gate

    # -- grounding -----------------------------------------------------------
    def _handle_grounding(self, g: Grounding):
        self.last_grounding = g
        if g.error:
            self.events.append(f"grounding error ({g.source}): {g.error}")
            return
        frame = self.pending_frame
        self.last_sync_ts = g.frame_ts_ms
        if frame is None:
            return
        H, W = frame.shape[:2]
        if not g.found:
            if self.tracker.status in (TRACKING, REACQUIRING):
                self.absent_votes += 1
                if self.absent_votes >= self.absent_votes_needed:
                    self.tracker.force_lost()
                    self.events.append(f"t={g.frame_ts_ms:.0f}ms grounder: object absent -> LOST")
            return
        self.absent_votes = 0
        box = g.bbox_px(W, H)
        if box is None or box[2] < 4 or box[3] < 4:
            return
        # Plausibility gate: a low-confidence grounding whose box is wildly smaller/larger than
        # the object we already know is far more likely a distractor or noise blob.
        if self.known_box_area and g.confidence < self.trust_confidence:
            ratio = (box[2] * box[3]) / self.known_box_area
            if not (1.0 / self.max_size_change) <= ratio <= self.max_size_change:
                self.events.append(f"t={g.frame_ts_ms:.0f}ms rejected {g.source} grounding: size x{ratio:.2f} "
                                   f"vs known object (confidence {g.confidence:.2f})")
                return
        if self.tracker.initialized and self.tracker.status == TRACKING:
            tracked = self.tracker.bbox_at(g.frame_ts_ms)
            if tracked is not None and bbox_iou(tracked, box) >= 0.15:
                return  # grounding agrees with the tracker: keep tracking, sync refreshed
            self.events.append(f"t={g.frame_ts_ms:.0f}ms drift: grounder disagrees with tracker, re-seeding")
        self.tracker.init_from_box(frame, box, g.frame_ts_ms)
        self.events.append(f"t={g.frame_ts_ms:.0f}ms seeded from {g.source} ({g.latency_ms:.0f} ms)")

    def _maybe_submit(self, work, ts, description):
        if self.grounder.busy:
            return
        since = math.inf if self.last_submit_ts is None else ts - self.last_submit_ts
        status = self.tracker.status
        if not self.tracker.initialized or status == LOST:
            due = since >= self.lost_retry_ms or self.last_submit_ts is None
        elif status == REACQUIRING:
            due = since >= self.lost_retry_ms
        else:
            due = since >= self.refresh_ms
        if due and self.grounder.submit(work, description, ts):
            self.pending_frame = work
            self.last_submit_ts = ts

    # -- core API ------------------------------------------------------------
    def process_frame(self, frame, timestamp_ms, description):
        """Process one BGR frame. Never blocks on the grounder. Returns a result dict."""
        t0 = time.perf_counter()
        H0, W0 = frame.shape[:2]
        s = min(1.0, self.work_width / float(W0))
        work = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1.0 else frame

        g = self.grounder.poll()
        if g is not None:
            self._handle_grounding(g)
        st = self.tracker.update(work, timestamp_ms)
        if st.status == TRACKING and st.geom is not None:
            self.known_box_area = float(st.geom["bbox"][2] * st.geom["bbox"][3])
        self._maybe_submit(work, timestamp_ms, description)

        inv = 1.0 / s
        res = {
            "frame_idx": self.frame_idx,
            "timestamp_ms": round(float(timestamp_ms), 2),
            "status": st.status,
            "centroid_px": None,
            "centroid_norm": None,
            "bbox": None,
            "obb": None,
            "orientation_deg": None,
            "area_px": 0,
            "area_pct": 0.0,
            "displacement_px": 0.0,
            "velocity_px_s": [0.0, 0.0],
            "confidence": round(st.confidence, 3),
        }
        mask_full = None
        if st.geom is not None:
            gm = st.geom
            cx, cy = gm["centroid"][0] * inv, gm["centroid"][1] * inv
            x, y, w, h = gm["bbox"]
            area = gm["area_px"] * inv * inv
            res.update({
                "centroid_px": [round(cx, 2), round(cy, 2)],
                "centroid_norm": [round(cx / W0, 5), round(cy / H0, 5)],
                "bbox": [int(round(x * inv)), int(round(y * inv)), int(round(w * inv)), int(round(h * inv))],
                "obb": {
                    "center": [round(gm["obb"]["center"][0] * inv, 2), round(gm["obb"]["center"][1] * inv, 2)],
                    "size": [round(gm["obb"]["size"][0] * inv, 2), round(gm["obb"]["size"][1] * inv, 2)],
                    "angle_deg": round(gm["obb"]["angle_deg"], 2),
                },
                "orientation_deg": round(gm["orientation_deg"], 2),
                "area_px": int(round(area)),
                "area_pct": round(100.0 * area / (W0 * H0), 4),
                "displacement_px": round(st.displacement * inv, 2),
                "velocity_px_s": [round(st.velocity[0] * inv, 1), round(st.velocity[1] * inv, 1)],
            })
            mask_full = st.mask if s == 1.0 else cv2.resize(st.mask, (W0, H0), interpolation=cv2.INTER_NEAREST)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        res["latency_ms"] = round(latency_ms, 3)
        res["fps_instant"] = round(1000.0 / latency_ms, 1) if latency_ms > 0 else None
        res["vlm_sync_age_ms"] = None if self.last_sync_ts is None else round(timestamp_ms - self.last_sync_ts, 1)
        res["grounding_source"] = self.last_grounding.source if self.last_grounding else None
        res["event"] = st.event
        self.frame_idx += 1
        # Full-resolution mask/contour of this frame, for overlays (not part of the JSON result).
        self.last_mask = mask_full
        self.last_contour = (st.geom["contour"] * inv).astype(np.int32) if st.geom else None
        return res

    def close(self):
        self.grounder.close()


# ---------------------------------------------------------------------------
# Visual overlay
# ---------------------------------------------------------------------------

STATUS_COLORS = {TRACKING: (60, 200, 60), REACQUIRING: (0, 190, 255), LOST: (60, 60, 230)}


def draw_overlay(frame, res, mask, contour, prompt, loop_fps):
    out = frame.copy()
    color = STATUS_COLORS.get(res["status"], (200, 200, 200))
    if mask is not None:
        tint = np.zeros_like(out)
        tint[mask > 0] = color
        out = cv2.addWeighted(out, 1.0, tint, 0.45, 0)
    if contour is not None:
        cv2.drawContours(out, [contour], -1, (255, 255, 255), 2)
    if res["bbox"]:
        x, y, w, h = res["bbox"]
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 1)
    if res["centroid_px"]:
        cx, cy = int(res["centroid_px"][0]), int(res["centroid_px"][1])
        cv2.drawMarker(out, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 18, 2)
        ang = math.radians(res["orientation_deg"])
        L = max(20.0, 0.7 * math.sqrt(res["area_px"]))
        tip = (int(cx + L * math.cos(ang)), int(cy - L * math.sin(ang)))  # screen CCW convention
        cv2.arrowedLine(out, (cx, cy), tip, (255, 255, 0), 2, tipLength=0.25)
    h = out.shape[0]
    cv2.rectangle(out, (8, 8), (8 + 170, 38), color, -1)
    cv2.putText(out, res["status"], (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    age = res["vlm_sync_age_ms"]
    info = f"FPS {loop_fps:5.1f}  proc {res['latency_ms']:.1f}ms  VLM age {'-' if age is None else f'{age/1000:.1f}s'}"
    cv2.putText(out, info, (8, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    cv2.putText(out, info, (8, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(out, f'"{prompt}"', (8, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return out


# ---------------------------------------------------------------------------
# Frame sources (video file, camera, HTTP/RTSP stream, frame directory)
# ---------------------------------------------------------------------------

def open_source(args):
    """Yield (frame_bgr, timestamp_ms, native_fps) from --video or --live."""
    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            raise SystemExit(f"Cannot open video {args.video!r}")
        fps = cap.get(cv2.CAP_PROP_FPS) or args.fps
        def gen():
            i = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame, i * 1000.0 / fps, fps
                i += 1
            cap.release()
        return gen(), fps
    src = args.live
    p = Path(src)
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        if not files:
            raise SystemExit(f"No images in {src!r}")
        def gen():
            for i, f in enumerate(files):
                frame = cv2.imread(str(f))
                if frame is not None:
                    yield frame, i * 1000.0 / args.fps, args.fps
        return gen(), args.fps
    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open live source {src!r}")
    fps = cap.get(cv2.CAP_PROP_FPS) or args.fps
    def gen():
        t_start = time.perf_counter()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame, (time.perf_counter() - t_start) * 1000.0, fps  # wall-clock timestamps
        cap.release()
    return gen(), fps


def parse_bbox(text):
    vals = [float(v) for v in text.split(",")]
    if len(vals) != 4:
        raise argparse.ArgumentTypeError("--init-bbox expects x,y,w,h")
    return vals


def main(argv=None):
    ap = argparse.ArgumentParser(description="Plain-English object segmentation & localisation (Level 3).")
    ap.add_argument("--prompt", required=True, help='plain-English description, e.g. "the red coffee mug"')
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="path to a complete video file")
    src.add_argument("--live", help="camera index (0), frame directory, or HTTP/RTSP stream URL")
    ap.add_argument("--grounder", default="auto", choices=["auto", "api", "color", "mock", "manual"])
    ap.add_argument("--mock-grounding", help="JSON file with a grounding answer (e.g. pasted from a web chat)")
    ap.add_argument("--init-bbox", type=parse_bbox, help="manual grounding x,y,w,h in input-frame pixels")
    ap.add_argument("--out", default=str(HERE / "out"))
    ap.add_argument("--work-width", type=int, default=640, help="processing width (frames are downscaled)")
    ap.add_argument("--fps", type=float, default=30.0, help="fps for frame directories / unknown sources")
    ap.add_argument("--refresh-s", type=float, default=3.0, help="VLM keyframe refresh while TRACKING")
    ap.add_argument("--lost-retry-s", type=float, default=1.0, help="VLM retry interval while LOST/REACQUIRING")
    ap.add_argument("--fast", action="store_true",
                    help="process a video file as fast as possible instead of at its native fps "
                         "(by default files are paced like a live stream so async VLM answers arrive in time)")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--show", action="store_true", help="live preview window (press q to quit)")
    ap.add_argument("--no-video", action="store_true", help="do not write annotated.mp4")
    args = ap.parse_args(argv)

    frames, native_fps = open_source(args)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    first = next(frames, None)
    if first is None:
        raise SystemExit("Source produced no frames.")
    H0, W0 = first[0].shape[:2]
    backend = make_backend(args.grounder, mock_file=args.mock_grounding, init_bbox=args.init_bbox,
                           frame_size=(W0, H0), description=args.prompt)
    pipe = VisionPipeline(backend, work_width=args.work_width, refresh_s=args.refresh_s,
                          lost_retry_s=args.lost_retry_s)
    print(f"[vision] source={'video ' + args.video if args.video else 'live ' + args.live} "
          f"{W0}x{H0} @ {native_fps:.1f} fps | grounder={backend.name} | prompt={args.prompt!r}")

    writer = None
    if not args.no_video:
        writer = cv2.VideoWriter(str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 native_fps or 30.0, (W0, H0))
    tracks = open(out_dir / "tracks.jsonl", "w", encoding="utf-8")
    latencies, statuses = [], {}
    loop_fps, t_prev = 0.0, time.perf_counter()
    wall0 = time.perf_counter()

    def frame_iter():
        yield first
        yield from frames

    try:
        for frame, ts, _ in frame_iter():
            if args.video and not args.fast:
                lag = ts / 1000.0 - (time.perf_counter() - wall0)
                if lag > 0:
                    time.sleep(lag)
            res = pipe.process_frame(frame, ts, args.prompt)
            mask, contour = pipe.last_mask, pipe.last_contour
            now = time.perf_counter()
            dt = now - t_prev
            t_prev = now
            loop_fps = 0.9 * loop_fps + 0.1 * (1.0 / dt) if loop_fps and dt > 0 else (1.0 / dt if dt > 0 else 0.0)
            latencies.append(res["latency_ms"])
            statuses[res["status"]] = statuses.get(res["status"], 0) + 1
            tracks.write(json.dumps(res) + "\n")
            if writer is not None or args.show:
                vis = draw_overlay(frame, res, mask, contour, args.prompt, loop_fps)
                if writer is not None:
                    writer.write(vis)
                if args.show:
                    cv2.imshow("ATLAS Level 3 — vision", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
            if args.max_frames and res["frame_idx"] + 1 >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        tracks.close()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()
        pipe.close()

    lat = np.array(latencies) if latencies else np.zeros(1)
    summary = {
        "frames": len(latencies),
        "avg_latency_ms": round(float(lat.mean()), 3),
        "p95_latency_ms": round(float(np.percentile(lat, 95)), 3),
        "max_latency_ms": round(float(lat.max()), 3),
        "processing_fps_avg": round(1000.0 / float(lat.mean()), 1) if lat.mean() > 0 else None,
        "status_counts": statuses,
        "grounding_requests": pipe.grounder.requests,
        "last_grounding_error": pipe.grounder.last_error,
        "events": pipe.events[-50:],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[vision] frames={summary['frames']} avg={summary['avg_latency_ms']}ms "
          f"p95={summary['p95_latency_ms']}ms (~{summary['processing_fps_avg']} FPS) statuses={statuses}")
    print(f"[vision] wrote {out_dir / 'tracks.jsonl'}" + ("" if args.no_video else f" and {out_dir / 'annotated.mp4'}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
