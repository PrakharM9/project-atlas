# Level 3 — Engineering Questionnaire Answers

All numbers below were measured with `candidate/vision/test_and_benchmark.py` on this laptop (2-core CPU, no GPU, OpenCV 5.1.0); raw results are in `candidate/vision/out/benchmark.json`.

## 1. Hybrid Architecture & Sampling Rate

The VLM/LLM call runs on a single background worker (`AsyncGrounder` in `grounder.py`). The frame loop only calls `submit()`, which returns immediately and is skipped if a request is already in flight, and `poll()`, so it never waits on the network. Each answer is tied to the timestamp of the frame it was asked about. It seeds GrabCut and an HSV foreground/background colour model, and every frame is then segmented by a fast likelihood-map tracker in a motion-predicted window (`MaskTracker` in `segmenter_tracker.py`). Keyframes are re-sent every 3 s while TRACKING and every 1 s while LOST/REACQUIRING. Across 5 runs at 640×480 I measured an average of 6–20 ms per frame and a **p95 of 11–29 ms (≈ 35–89 FPS)**; the spread comes from other load on this 2-core machine. 1280×960 input, downscaled to a 640 working width, gave a p95 of 12–30 ms. With a mock VLM that takes 300 ms to answer, the worst single frame took 41–139 ms, never as long as the VLM itself, so the loop never waited on it.

## 2. Mask Image Processing

The thresholded likelihood mask is cleaned in `clean_mask`:
- an elliptical morphological **open** removes speckle, then a **close** bridges small gaps;
- `connectedComponentsWithStats` keeps the single best component, chosen by area weighted by its distance to the predicted position;
- holes are filled from the component's external contour.

`mask_geometry` computes everything from that mask:
- area and centroid come from image moments;
- the orientation angle is the principal axis, `0.5·atan2(2μ11, μ20−μ02)`, reported counter-clockwise on screen in (−90°, 90°];
- the axis-aligned bbox comes from `boundingRect` and the oriented box from `minAreaRect`.

Jitter and teleport filtering rejects a frame when:
- its area falls outside ×0.4–×2.5 of the running area;
- its centroid jumps more than 2.5 object radii from the motion-predicted position;
- its mean likelihood is below 0.65.

To check accuracy, I unit-tested 7 synthetic rotated rectangles (−75° to 89°) rasterised exactly from ground truth. Angle error was ≤ 0.024°, area error ≤ 0.05 %, and centroid error ≤ 0.34 px, which is within the half-pixel quantisation limit. I also cleaned a noisy mask with holes and a distractor blob; it kept 1 component with IoU 0.990 against the true object. In the end-to-end clip, the median centroid error while TRACKING was 0.13 px.

## 3. Failure & Re-Acquisition Handling

A frame whose candidate fails the confidence, area or teleport checks reports **`area_px = 0` and no mask**. The status becomes `REACQUIRING` for up to 3 frames and then `LOST`. The VLM answering "not found" twice in a row also forces `LOST`. Drift is caught at each keyframe: if the VLM box overlaps the tracker's box for that same timestamp with IoU < 0.15, the tracker is re-seeded. Low-confidence re-groundings more than 4× smaller or larger than the known object are ignored. I added that gate after the compressed-video test showed a small reddish compression artefact being grounded as the object during the absence.

While LOST, the tracker runs a stricter whole-frame search (likelihood ≥ 0.72) and the VLM is retried every second. Any new candidate stays `REACQUIRING` until it has been consistent for 3 frames, then becomes `TRACKING`. In the test clip the object is removed for 1 s. Across three runs (mock VLM, offline colour grounder, and MPEG-4-compressed video), no absent frame had a mask, and the status went `LOST → REACQUIRING → TRACKING` 2–3 frames after the object came back.

## 4. Live API Readiness

Install with `pip install -r candidate/vision/requirements.txt`. Then set `VISION_API_URL`, `VISION_API_KEY` and `VISION_MODEL`, either in the shell or in `candidate/vision/.env` copied from `.env.example`. Both OpenAI-compatible chat-completions and Gemini `generateContent` URLs work; the format is inferred from the URL or set with `VISION_API_FORMAT`. Then run:
- `python runner.py --prompt "the silver wrench" --video clip.mp4`
- or `--live 0` for a webcam, `--live <frames_dir>` for a frame directory, or `--live <rtsp/http url>` for a stream.

Results go to `out/tracks.jsonl` and `out/annotated.mp4`. I checked both API formats against a local fake server: correct auth header, JPEG attached, the description in the prompt, and fenced JSON parsed. **I have not run it against a real paid endpoint.** The main remaining weakness is that the per-frame tracker is colour-based. A low-saturation object on a similar background, or a same-coloured distractor next to it, can drift until the next 3 s keyframe corrects it. Strong lighting changes are also only partly absorbed by the slow histogram adaptation.
