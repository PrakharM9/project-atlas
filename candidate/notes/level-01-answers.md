# Level 1 — Engineering Answers

> Draft prepared with AI assistance (Claude Code). Reviewed and edited by: Prakhar — _please review every answer and complete the marked item in Q4 yourself before committing._

## 1. Language & Routing Approach

JavaScript (`js-module` mode), so the same controller runs headless and in the 3D dashboard. The controller (`candidate/controller/missionController.js`) reads the module, destination and obstacles from `scanEnvironment()` / `getObjectPose()` and plans every motion with side-effect-free tools only. Free-space transfers use a lazily validated roadmap (`candidate/strategies/pathPlanner.js`): top-down IK poses on a cylindrical grid around the base (arc between start and goal, radii 0.24–0.80 m, regular heights plus "just above each obstacle top" heights), A* by estimated move time, swept `checkCollision` on the candidate path's edges, block failing edges and re-search, then shortcut redundant waypoints. Approaches and retreats are vertical lines. No coordinates or waypoints are hardcoded.

## 2. Physical Limits & Swept Collisions

The rule that shaped the design most: a *rejected* `moveJoints`/`moveToPose` still increments `collisionCount` (and a failed IK inside `moveToPose` increments `constraintViolationCount`), so "try a move and fall back" fails the mission. Because `checkCollision({fromJoints, toJoints})` with margin 0 uses exactly the same sampling and scene (including the carried box) as `moveJoints`, the controller only executes segments it has already proven clear. Transfer edges were planned with a 12 mm safety margin first, then 5 mm, then the exact check as a fallback (Level 2 optimization later changed the first margin to 8 mm; see `candidate/experiments/OPTIMIZATION_NOTES.md`).

## 3. Fault & Uncertainty Recovery

After every `closeGripper()` the controller checks the result code and `inspectGripper().holdingObjectId`. On `GRIPPER_SLIP_FAULT` it calls `openGripper()` and retries in place (max 3 attempts); any other grasp failure aborts safely without further motion. For sensor noise: noise is only applied to *unheld* objects, so after grasping, `getObjectPose()` returns the true module position. The controller measures the real module-to-TCP offset and aims the TCP at `destination − offset` (same jaw yaw during the carry, so the offset is constant). Across `soak_test_fault` seeds 1, 7, 13, 42, 77, 99, 123 and 2024 placement error was 0.00 mm. Release is 6 mm above the surface (limit 45 mm).

## 4. Custom Scenario & Verification

`candidate/experiments/custom_column_and_angled_wall.json`: a 0.94 m column (too tall to overfly) on the outer route, a yawed (0.7 rad) 0.48 m partition on the mid route, off-axis stations at different radii, a rotated module (−0.9 rad), sensor noise and a first-attempt slip. It passes (`npm run sim -- --scenario candidate/experiments/custom_column_and_angled_wall.json --seed 42`). Layouts that could still break it: routes that require going around the *back* of the robot (the roadmap only spans the short arc ± 0.35 rad), passages narrower than the grid resolution, or an obstacle directly above a station blocking the vertical approach.

Detail I verified myself: I ran obstacle_pillar_shifted (seed 42) in the 3D dashboard at 1.0x playback with no environment adjustments. The arm went around the inside of the 0.88 m column (between the column and the robot base, low at about z = 0.15 m) rather than over or through it, and came down vertically onto EM-01 before closing the gripper. The run finished in 6.2388 s with 0 collisions, 0 violations and a minimum observed clearance of 0.0013 m, matching the terminal output from `npm run sim -- --scenario obstacle_pillar_shifted --seed 42`. The execution log's TCP waypoints confirm the inside route: the crossing passes at radius 0.38 m from the base, while the column's inner edge is at about 0.47 m (centre x = 0.54 m, radius 0.068 m).
