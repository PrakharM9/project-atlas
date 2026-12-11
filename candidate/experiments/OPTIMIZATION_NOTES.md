# Level 2 — Optimization Notes

All numbers below come from:

```bash
npm run benchmark -- --scenario baseline,obstacle_barrier,obstacle_pillar_shifted,obstacle_inner_block,efficiency_corridor,soak_test_fault --runs 2 --save-baseline     # before
npm run benchmark -- --scenario baseline,obstacle_barrier,obstacle_pillar_shifted,obstacle_inner_block,efficiency_corridor,soak_test_fault --runs 2 --compare-baseline  # after each change
```

(2 seeded runs per scenario, startSeed = 100; 12 runs total.)

## Baseline (Level 1 controller, saved to `baseline_metrics.json`)

| Scenario | simTime (s) | joint (rad) | path (m) | cmds |
|---|---|---|---|---|
| baseline | 4.946 | 7.021 | 1.703 | 8 |
| obstacle_barrier | 5.476 | 8.954 | 1.855 | 9 |
| obstacle_pillar_shifted | 6.659 | 10.811 | 1.756 | 11 |
| obstacle_inner_block | 7.235 | 11.641 | 2.328 | 12 |
| efficiency_corridor | 6.768 | 8.234 | 1.809 | 12 |
| soak_test_fault | 6.182 | 9.152 | 1.878 | 11 |
| **Aggregate** | **6.211** | **9.302** | **1.888** | **10.5** |

12/12 pass, 0 collisions, 0 violations.

## Diagnosis

Per-move logs (`logs/sim_*.json`) showed:

- Speed was already at the cap (`speedScale = 1.0`, the real limit per `packages/robot-model/index.js`; the "0.80 cap" in REC-02 is false).
- Every move pays 0.15 s overhead **plus** an acceleration ramp: the simulator times moves with a triangular/trapezoidal profile (`computeJointMoveDuration`). A 10 cm vertical approach cost ~0.54 s and even a 4 cm hop ~0.39 s. The four vertical approach/lift/descend/retreat moves were ~2.1 s of the 4.9 s baseline cycle.
- The planner's edge cost used velocity only, so it under-priced short hops and did not prefer fewer, longer moves.
- Free-space routes in obstacle scenarios used several waypoints (9–12 commands), and the transit from home in `efficiency_corridor` needed 3 moves because of the 12 mm clearance margin near the overhead duct.

## Hypotheses & experiments

| # | Hypothesis | Change | Aggregate result vs baseline |
|---|---|---|---|
| H1 | Shorter vertical strokes cut the acceleration-limited hops | approachHeight 0.10 → 0.08 / 0.06 / 0.05 / 0.04 | +1.7% / +2.9% / +3.7% / +5.8% time |
| H2 | Exact timing model + merging a whole phase into fewer moves removes command overhead | cost = simulator profile; `smoothPhase` greedy shortcut over start→route→approach | +5.2% time (approach 0.06); **no merges into the grasp/release pose** |
| H2b | Why no merges? | Debug: home→grasp direct segment drifts **27.8 mm** sideways below the module top (pre→grasp: 0.8 mm) | Guard correctly rejects it: open jaws have only 20 mm side clearance. Kept the guard. |
| H3 | Slightly tighter free-space clearance lets routes use fewer waypoints | routeMargin 12 mm → 8 mm (5 mm, 0 mm fallbacks unchanged), approachHeight 0.05 | **+8.4% time** (chosen) |

## Final (chosen) configuration

`speedScale 1.0`, `approachHeight 0.05 m`, `routeMargins [0.008, 0.005, 0]`, exact timing cost, phase smoothing with jaw-clearance guards (TCP must stay within (110 − 70)/2 − 5 = 15 mm of the vertical while the jaws are below module top + 10 mm).

| Scenario | simTime (s) | Δ time | joint (rad) | path (m) | cmds |
|---|---|---|---|---|---|
| baseline | 4.556 | −0.390 | 6.481 | 1.548 | 8 |
| obstacle_barrier | 5.086 | −0.390 | 8.747 | 1.746 | 9 |
| obstacle_pillar_shifted | 6.239 | −0.420 | 10.223 | 1.552 | 11 |
| obstacle_inner_block | 6.923 | −0.312 | 11.207 | 2.046 | 13 |
| efficiency_corridor | 5.546 | −1.222 | 7.818 | 1.607 | 10 |
| soak_test_fault | 5.798 | −0.384 | 8.954 | 1.772 | 11 |
| **Aggregate** | **5.691** | **+8.37%** | **8.905 (+4.27%)** | **1.712 (+9.35%)** | **10.33 (+1.62%)** |

Still 12/12 pass, 0 collisions, 0 violations; Level 1 validator still PASS; soak_test_fault passes on seeds 1, 7, 13, 42, 77, 99, 123, 2024; custom scenario passes.

## Trade-offs accepted

- **Clearance:** free-space routes now keep ≥ 8 mm from scanned obstacles (was 12 mm). Collision checking itself is untouched and exact; only the extra safety buffer shrank. Fallbacks to 5 mm and 0 mm are only used if no route exists with the larger margin.
- **Approach stroke:** vertical approach starts 50 mm above the grasp point (jaw tips ~10 mm above the module top) instead of 100 mm. Less tolerance for an unexpectedly tall module.
- **Not taken:** removing the post-release retreat (~0.39 s) or allowing non-vertical entry into the grasp would be faster, but would drag the jaws past the module on real hardware. Kept for safety.
- `obstacle_inner_block` gained one command (12 → 13) under the tighter margin but is still 0.31 s faster.
