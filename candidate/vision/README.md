# Level 3 — Live Prompt-Driven Object Segmentation & Localization

Locate and segment an object described in plain English (`"the red coffee mug near the left edge"`)
in a **video file** or a **live stream**, at high frame rate on a CPU, with a pluggable VLM/LLM for
the language part. Independent of the ATLAS-6R simulator.

## Quick start (≈ 2 minutes)

```powershell
cd candidate/vision
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt      # Linux/macOS: .venv/bin/python
.venv\Scripts\python test_and_benchmark.py                    # 21 checks + FPS benchmark, ~25 s
```

### With the evaluator's live API key (no code edits)

```powershell
copy .env.example .env        # then fill in VISION_API_URL / VISION_API_KEY / VISION_MODEL
# or set them in the shell:
$env:VISION_API_URL="https://api.openai.com/v1/chat/completions"
$env:VISION_API_KEY="..."
$env:VISION_MODEL="gpt-4o-mini"

.venv\Scripts\python runner.py --prompt "the silver wrench" --video path\to\clip.mp4
.venv\Scripts\python runner.py --prompt "the person holding a backpack" --live 0 --show      # webcam
.venv\Scripts\python runner.py --prompt "the red mug" --live path\to\frames_dir              # frame stream
.venv\Scripts\python runner.py --prompt "the red mug" --live http://host:8080/video          # HTTP/RTSP
```

Gemini works the same way: set `VISION_API_URL=https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent`
(format is inferred from the URL; `VISION_API_FORMAT=openai|gemini` forces it).

### Without an API key (offline modes)

| `--grounder` | How the object is found | Use |
|---|---|---|
| `color` (auto if the prompt has a colour word) | largest blob of that colour (HSV) | quick webcam/video demos: `--prompt "the red box"` |
| `mock --mock-grounding answer.json` | replays a JSON answer, e.g. pasted from a web chat: `{"found": true, "bbox": [x0,y0,x1,y1]}` (0-1000) | reproduce a VLM answer offline |
| `manual --init-bbox x,y,w,h` | a box you give in input pixels | any object, no colour needed |
| `api` (auto when the 3 env vars are set) | VLM/LLM REST call | live evaluation |

Outputs go to `candidate/vision/out/` (change with `--out`): `tracks.jsonl`, `annotated.mp4`
(`--no-video` to skip), `summary.json`. Video files are processed at their native frame rate
(like a live stream, so asynchronous VLM answers arrive in time); `--fast` processes as fast as possible.

## Architecture

```
frame ──► VisionPipeline.process_frame(frame, timestamp_ms, description) ──► result dict
              │  (same call for --video and --live)
              ├─ poll AsyncGrounder (non-blocking) ── finished answer? ─► seed / correct tracker
              ├─ MaskTracker.update()  ← every frame, ~5-15 ms on CPU
              │     colour likelihood (HSV fg/bg histograms) in a motion-predicted window
              │     → threshold → clean_mask (open/close, best component, hole fill)
              │     → temporal validation (area spike / teleport / confidence) → state machine
              │     → mask_geometry (moments, PCA angle, bbox, min-area rect)
              └─ maybe submit a keyframe to AsyncGrounder (background thread)
                    at start, every 3 s while TRACKING, every 1 s while LOST/REACQUIRING
```

| File | Role |
|---|---|
| `grounder.py` | `VisionGrounder` (OpenAI-compatible / Gemini REST, env-configured), `LocalColorGrounder`, `MockGrounder`, `ManualGrounder`, `AsyncGrounder` (single worker thread, `submit()`/`poll()` never block), structured JSON grounding prompt |
| `segmenter_tracker.py` | GrabCut seeding from the grounding box, HSV likelihood model, per-frame mask propagation, `clean_mask`, `mask_geometry`, TRACKING/REACQUIRING/LOST state machine |
| `runner.py` | `VisionPipeline.process_frame()`, CLI, frame sources, overlay renderer, JSONL/MP4 writers |
| `test_and_benchmark.py` | geometry unit tests, end-to-end absence/re-acquisition tests, CPU benchmark |

### Key design decisions

- **Never block on the VLM.** One background worker; the frame loop only `poll()`s. While a request is in
  flight the tracker keeps running; the answer is applied to the *frame it was asked about*
  (`frame_ts_ms`) and compared with the tracker's box at that time, so late answers do not yank the mask.
- **The VLM seeds, the tracker measures.** A grounding box only seeds GrabCut + the colour model; every
  reported mask comes from the per-frame likelihood map, and every metric is computed from that mask.
- **No hallucinated masks.** A rejected frame reports `area_px = 0`. Status: `TRACKING` → (rejected)
  `REACQUIRING` with area 0 for ≤ 3 frames → `LOST`. A new candidate (from global search or the VLM) is
  `REACQUIRING` until it is consistent for 3 frames, then `TRACKING`. The VLM answering "not found"
  twice forces `LOST`.
- **Jitter / teleport rejection.** Candidates must keep area within ×0.4–×2.5 of the running object area,
  stay within 2.5 object radii of the motion-predicted centroid, and have mean likelihood ≥ 0.65
  (≥ 0.72 for whole-frame re-acquisition). Low-confidence re-groundings more than 4× smaller/larger than
  the known object are rejected (found by testing on compressed video, see below).
- **Drift correction.** Keyframe groundings every 3 s; IoU < 0.15 with the tracked box at that timestamp
  re-seeds the tracker.

## Output format (`out/tracks.jsonl`, one object per frame)

```json
{"frame_idx": 40, "timestamp_ms": 1333.33, "status": "TRACKING",
 "centroid_px": [233.1, 259.4], "centroid_norm": [0.36422, 0.54042],
 "bbox": [186, 232, 95, 56], "obb": {"center": [...], "size": [...], "angle_deg": ...},
 "orientation_deg": 23.71, "area_px": 3958, "area_pct": 1.2885,
 "displacement_px": 2.4, "velocity_px_s": [71.2, 5.3], "confidence": 0.998,
 "latency_ms": 8.1, "fps_instant": 123.4, "vlm_sync_age_ms": 1333.3,
 "grounding_source": "mock-oracle", "event": "confirmed"}
```

- Pixel values are in **input-frame** pixels (processing happens at `--work-width`, default 640, then scaled back).
- `orientation_deg`: principal axis from image moments, **counter-clockwise from the image +x axis as seen
  on screen**, range (-90, 90]. `obb.angle_deg` is OpenCV's `minAreaRect` angle.
- `fps_instant` = 1000 / this frame's processing latency; `vlm_sync_age_ms` = time since the frame of the
  last successful grounding (`null` before the first one); `status` ∈ `TRACKING | REACQUIRING | LOST`.

## Verification (`test_and_benchmark.py`) — results on this laptop (2-core CPU, no GPU)

| Check | Result |
|---|---|
| Geometry: 7 synthetic rotated rectangles (-75° … 89°) vs exact ground truth | angle error ≤ 0.024°, area error ≤ 0.05 %, centroid error ≤ 0.34 px (half-pixel quantisation bound for grid-aligned edges) |
| Mask cleaning (salt noise, holes, distractor blob) | IoU 0.990 with the clean object, 1 component |
| End-to-end, async mock VLM with 300 ms latency, real-time paced | no mask in any absent frame; `LOST → REACQUIRING → TRACKING` 2 frames after re-entry; centroid error median 0.13 px; worst frame latency 41–139 ms across runs vs 300 ms VLM latency (loop never blocked) |
| Same with the offline colour grounder, and on the MPEG-4-compressed clip | all pass (centroid error median ≤ 0.23 px) |
| CPU benchmark, 640×480 | avg ≈ 6–20 ms, **p95 ≈ 11–29 ms → 35–89 FPS** across 5 runs (varies with machine load; ≥ 15 FPS required) |
| CPU benchmark, 1280×960 input (2× upscaled clip) | avg ≈ 7–22 ms, p95 ≈ 12–30 ms → 33–84 FPS |

`out/` holds the artefacts of the last test run: `sample_input.mp4` (synthetic clip), `annotated.mp4`
(overlay), `tracks.jsonl`, `benchmark.json` (every check + latency stats).

The API adapter was verified without a paid key against a local fake server for both the OpenAI and
Gemini formats (correct auth header, JPEG attached, prompt contains the description, fenced JSON reply
parsed), and `runner.py` switched to `grounder=api` from the three environment variables alone.

## Known limitations / edge cases

- The fast tracker is **colour-based**: an object with the same colours as the background or as a nearby
  distractor can drift or be confused; keyframe re-grounding (3 s) and the size/teleport gates limit
  this, but a textureless grey object on a grey table is hard.
- Strong lighting changes are only partially absorbed (slow histogram adaptation).
- Grounding quality depends on the VLM; small/ambiguous objects may be boxed loosely (GrabCut then
  segments the dominant region in the box).
- The offline colour grounder only understands colour words.
