# AI Conversation Record — PROJECT ATLAS Assessment

- **Candidate:** Prakhar
- **AI assistant:** Claude Code (desktop app, model Claude Opus 5.5)
- **Branch:** `prakhar`
- **Date:** 2026-12-11

This is a structured, chronological record of the AI-assisted session. Commands and results below are the ones actually run in the session; prompts are summarized faithfully (the full transcript can be exported from the Claude app if a verbatim copy is required).

---

## Session 1 — Repository analysis (no changes)

**My prompt (summary):** Act as a senior engineer helping with the assessment; first analyze the repository without modifying anything, then wait for the task instructions.

**What the AI did:**
- Listed tracked files; read `README.md`, `AGENTS.md`, `package.json`, `candidate/atlas.config.json`, `assessment/level-01/TASK.md`, `docs/API_AND_ROBOT.md`, the starter controller.
- Findings: Node.js ≥ 20 ES-module simulator (`packages/` protected), CLI in `cli/`, Vite + Three.js dashboard, tests via `node --test`. Controller starter was an empty stub. Level 2 sealed until Level 1 passes; Level 3 independent.
- Environment problem found: **Node.js was not installed / not on PATH** (`node: command not found`); Python 3.10 and 3.12 present. Repo was on `main` while the README requires a personal branch.

**Files modified:** none.

---

## Session 2 — Branch, installation, Task 1 analysis

**My prompt (summary):** Give installation steps (permission may be granted to install); use branch name `prakhar`; analyze Task 1 in detail before modifying files.

**Actions & results:**
- `git checkout -b prakhar` → switched to new branch.
- Inspected all 5 public scenarios, `packages/robot-tools`, `simulation-engine` (motion, gripper, noise, scoring), `collision-engine` (capsules, carried-box OBB, swept checks), `cli/validate.js`, `cli/runner.js`, Level 1 questionnaire.

**Key findings that drove the design:**
1. A *rejected* move still increments `collisionCount`; failed IK inside `moveToPose` increments `constraintViolationCount` → every motion must be proven safe before execution.
2. `solveIK`, `computeFK`, `checkCollision` are side-effect-free.
3. `checkCollision({fromJoints,toJoints})` with margin 0 uses the identical `checkSweptPath` sampling and scene as `moveJoints` → a pre-checked segment cannot be rejected.
4. Sensor noise (≤10 mm XY) is a fixed per-seed offset applied only to *unheld* objects; held object poses are exact.
5. Slip fault is deterministic on grasp attempt #1 and does not count as a violation.
6. Release snaps the module to the surface; drop must be ≤ 45 mm.

**Proposed approach (accepted by me with "Yes, install and start"):** JavaScript controller + planner module; plan with pure tools only; vertical approaches; roadmap search for transfers; slip retry; measure true held offset to cancel sensor noise; deterministic.

---

## Session 3 — Installation

- `winget` was **not available** on this machine.
- PowerShell `Invoke-RestMethod` and Windows `curl` to `nodejs.org` failed with `SEC_E_UNTRUSTED_ROOT`; other HTTPS sites (npm registry, GitHub) worked.
- Debugging: `openssl s_client` showed a genuine certificate (`CN=nodejs.org`, issuer Google Trust Services WE1) → the Windows root store was missing that root; this was **not** an interception. Certificate verification was *not* disabled; instead the download was verified against Git for Windows' bundled Mozilla CA store (`curl --cacert /mingw64/etc/ssl/certs/ca-bundle.crt`).
- Downloaded `node-v22.24.0-win-x64.zip` + `SHASUMS256.txt` from nodejs.org; `sha256sum -c` → **OK**.
- Extracted to `%LOCALAPPDATA%\Programs\nodejs` and appended it to the **user** PATH. `node -v` → `v22.24.0`, `npm -v` → `10.9.9`.
- `npm install` → success. `npm run test` → **11 pass, 0 fail**. `npm run diagnostic` → ran OK.

---

## Session 4 — Level 1 implementation

**Files created/modified:**
- `candidate/strategies/pathPlanner.js` (new) — planning helpers: top-down IK branch selection, configuration/segment clearance, straight-line approaches with IK-seeded fallback, lazily validated cylindrical roadmap + A* (cost = simulator move-time model), waypoint shortcutting.
- `candidate/controller/missionController.js` (modified) — mission sequence: scan → pre-grasp route → vertical descent → grasp with slip retry + `inspectGripper` verification → measure held offset → lift → route to pre-release → descend → release (6 mm gap) → retreat. Fails safe (stops moving, reports stage) on any planning failure.

**First run results (all PASS, 0 collisions, 0 violations, dXY 0.00 mm):** baseline, obstacle_barrier, obstacle_pillar_shifted, obstacle_inner_block, soak_test_fault (seed 77). Execution log for soak: `GRIPPER_SLIP_FAULT` on attempt 1 → `openGripper` → grasp OK (dXY 2.1 mm from noisy reading, quality 0.968) → placed at destination center.

**Issue found & fixed — planning time:** `obstacle_inner_block` took ~7.1 s wall time (profiling script: 4512 collision checks, 2.8 s in checks, rest in repeated A* searches). Cause: start/goal connected to every roadmap node, so the lazy search re-ran A* once per blocked start/goal edge. Fix: connect start/goal to their 40 cheapest nodes, validated eagerly. Result: 0.08–0.61 s per scenario, all still passing.

---

## Session 5 — Custom scenario & validation

- Added `candidate/experiments/custom_column_and_angled_wall.json` (0.94 m column on the outer route, yawed 0.48 m partition, off-axis stations, rotated module, sensor noise, slip fault). `npm run sim -- --scenario candidate/experiments/custom_column_and_angled_wall.json --seed 42` → **PASS** (12 commands, detour used, dXY 0.00 mm).
- Noise robustness: `soak_test_fault` with seeds 1, 7, 13, 42, 77, 99, 123, 2024 → all **PASS**, dXY 0.00 mm.
- `npm run validate -- --level 1` → **PASS** (7/7 checks incl. deterministic repeatability). Validator wrote `assessment/results.json`, unsealed Level 2 files, and removed `assessment/level-02/LOCKED.md` (done by the validator, not edited by hand).
- `npm run test` → 11 pass, 0 fail.
- Drafted `candidate/notes/level-01-answers.md` (Q4 "detail verified yourself" left for the candidate to complete).

---

## Session 6 — Running from VS Code

**My prompt (summary):** `npm run validate -- --level 1` failed in VS Code with `ENOENT ... E:\Academics\project_atlas\package.json`.

**Diagnosis:** the terminal was in the parent folder `E:\Academics\project_atlas`; the project (and `package.json`) is in `E:\Academics\project_atlas\project-atlas`. Fix: `cd` into the project folder (or open that folder in VS Code). No code change.

---

## Session 7 — Level 2 (Black Box + Efficiency)

**My prompt:** "Yeah proceed with level 2".

**Part B baseline first (before any change):** `npm run benchmark -- --scenario baseline,obstacle_barrier,obstacle_pillar_shifted,obstacle_inner_block,efficiency_corridor,soak_test_fault --runs 2 --save-baseline` → 12/12 pass, avgSimTime 6.211 s, avgJoint 9.302 rad, avgPath 1.888 m, avgCmds 10.5. The new `efficiency_corridor` already passed with the Level 1 controller.

**Part A investigation:** read all 7 shift records and verified each claim in source:
- `ROBOT_MODEL.timing.maxSpeedScale = 1.0` → REC-02 / Shift Beta "0.80 cap" is false.
- Barrier 0.42 m in `obstacle_barrier.json` / `soak_test_fault.json` → Shift Alpha's 0.28 m / z = 0.36 m rule is outdated (0.28 m now only exists as `lower_baffle` in `efficiency_corridor`).
- REC-06 + `closeGripper` fault-injection branch → Shift Beta's "IK inaccuracy, rewrite kinematics" is a misdiagnosis.
- `packages/kinematics/index.js` seed defaults to `homeJoints` (REC-03 correct for raw function), but `tools.solveIK` in `packages/robot-tools/index.js` defaults to current joints (REC-03 partially accurate).
- MC-412 says noise ≤ 12 mm; scenario file uses 10 mm. MC-412 "slip recovery not implemented" is now outdated.
- REC-06's scenarioId `soak_test_station_a` does not exist in the repo (noted as a data-hygiene item).

**Part B optimization iterations (all measured with `--compare-baseline`):**
1. approachHeight sweep 0.08/0.06/0.05/0.04 → +1.7% / +2.9% / +3.7% / +5.8% time.
2. Found from `packages/robot-model/index.js` that move time is acceleration-limited (trapezoidal profile) + 0.15 s overhead; made planner cost match it and added `smoothPhase` (merge waypoints of a whole phase) with vertical station guards → +5.2%, but no merges into grasp/release.
3. Relaxed guard to jaw side clearance (15 mm) → identical numbers. Debug script measured home→grasp direct segment drifting 27.8 mm sideways below module top (pre→grasp 0.8 mm) → the guard is right to reject it; kept it.
4. Sweep of approachHeight × routeMargin: (0.05, 12 mm) +5.66%, (0.05, 8 mm) **+8.37%**, (0.06, 8 mm) +6.89% → chose 0.05 m / 8 mm.

**Final:** avgSimTime 6.211 → 5.691 s (+8.37%), joint +4.27%, path +9.35%, 12/12 pass, 0 collisions/violations. Level 1 validator re-run: PASS; soak seeds 1, 7, 13, 99, 123, 2024: PASS; custom scenario: PASS; `npm run test`: 11/11.

**Black Box:** `candidate/black-box/handover.json` (22 cited entries with explicit statuses), `store.js` (implemented scaffold API with validation + atomic writes, plus CLI), generated `handover.md`. Tested: export, query, invalid add rejected (exit 1), valid add persisted and read back from a new process, then store restored to 22 entries.

**Validation:** `npm run validate -- --level 2` → **PASS** (9/9 checks incl. both Black Box checks; validator-reported avgSimTime 5.6923 s vs baseline 6.211 s).

**Files created/modified in this session:** `candidate/strategies/pathPlanner.js` (timing model, `smoothPhase`, guards, obstacle-only margin check), `candidate/controller/missionController.js` (plan-then-smooth-then-execute phases, new settings), `candidate/black-box/handover.json`, `candidate/black-box/store.js`, `candidate/black-box/handover.md`, `candidate/experiments/OPTIMIZATION_NOTES.md`, `candidate/notes/level-02-answers.md`, `candidate/notes/level-01-answers.md` (margin note), `assessment/results.json` (validator). `candidate/experiments/baseline_metrics.json` was written by the benchmark but is listed in `.gitignore`.

---

## Session 8 — Dashboard "buttons not working" (bug introduced in Level 2, fixed)

**My prompt:** screenshot of `http://localhost:5173` with an empty scenario list, blank 3D view and unresponsive buttons.

**Debugging:** the Vite server log was clean. Opening the page in the built-in browser showed the console error `Module "node:url" has been externalized for browser compatibility`. `apps/dashboard/src/main.js` imports `candidate/black-box/store.js` into the browser, and the Level 2 `store.js` had top-level `node:fs` / `node:path` / `node:url` imports, which crashed the whole page script (the original scaffold had no imports, so the dashboard worked during Level 1).

**Fix (candidate/black-box/store.js only):** no top-level Node imports; Node built-ins are loaded lazily via dynamic `import()` only when running under Node. In the browser, `handover.json` is fetched over HTTP (read-only; `saveEntry` returns `READ_ONLY_IN_BROWSER`).

**Verified:** page reload, scenario list populated, Level Progression shows L1 DONE / L2 DONE; Run Controller on `obstacle_pillar_shifted` → "Mission complete in 6.239s"; "Check Black Box Store" → `{ ok: true, count: 22 }`; no new console errors. Node side re-checked: CLI `list`/`export` work, `npm run validate -- --level 2` PASS (both Black Box checks), `npm run test` 11/11.

**Remaining limitations (Level 1):**
- Roadmap only spans the short arc between start and goal ±0.35 rad; layouts requiring a route behind the robot are not searched.
- Grid resolution (~7 cm radial, ~8° angular, 10 cm vertical) may miss very narrow passages.
- Vertical approach assumed; an obstacle directly over a station would make the mission abort safely rather than succeed.
- Nothing committed or pushed yet (awaiting candidate approval).
