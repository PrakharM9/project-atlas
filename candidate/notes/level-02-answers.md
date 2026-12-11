# Level 2 — Engineering Answers

> Draft prepared with AI assistance (Claude Code). Reviewed and edited by: Prakhar — _please review, and complete the marked item in Q4 yourself._

## 1. Black Box Design

`candidate/black-box/handover.json` is the single source of truth: 22 entries, each with an id, category, an explicit status (`verified`, `outdated`, `false`, `misdiagnosis`, `partially-verified`, `resolved`, `open`), the claim, the reality, and citations to shift records (MC-412, REC-02, REC-03, REC-06, REC-07) or source files. `candidate/black-box/store.js` implements the scaffold API (`saveEntry` with validation and atomic writes, `listEntries`, `queryEntries`, `exportHandover`) plus a CLI (`summary`, `query`, `list`, `add`, `export`), and `handover.md` is generated from the JSON for humans and fresh AI chats. JSON keeps it diff-able in Git and machine-queryable without extra dependencies, and every claim must carry a source.

## 2. Contradictions Caught

(1) REC-02 and the Shift Beta note say "never exceed speedScale 0.80". That is false: `ROBOT_MODEL.timing.maxSpeedScale` is 1.0 in `packages/robot-model/index.js`, REC-02 only tested 1.2, and our controller runs all scenarios at 1.0 with zero violations. (2) The Shift Beta note blames the Station A grasp failure on IK and proposes rewriting `packages/kinematics/index.js`. That is a misdiagnosis: REC-06 shows `GRIPPER_SLIP_FAULT` with dXY = 9.4 mm (inside the 32 mm envelope), and the fault-injection branch in `closeGripper` (`packages/simulation-engine/index.js`) fails only on the first attempt; reopening and retrying succeeds. Also outdated: Shift Alpha's 0.28 m barrier / z = 0.36 m rule (MC-412 raised it to 0.42 m), MC-412's "slip recovery not implemented" (now implemented), and MC-412's 12 mm noise figure (the scenario uses 10 mm).

## 3. Optimization Hypothesis & Result

Bottleneck: speed was already at the 1.0 cap, but the simulator times each move with an acceleration-limited profile plus 0.15 s overhead, so short vertical hops (~0.39–0.54 s each, ~2.1 s of a 4.9 s cycle) and multi-waypoint routes dominated. Changes: the planner's edge cost now matches the simulator's timing model, each phase is smoothed into fewer moves, the vertical stroke went from 100 mm to 50 mm, and the free-space clearance margin went from 12 mm to 8 mm. Before → after (6 scenarios × 2 runs): avgSimTime 6.211 s → 5.691 s (+8.37%), avgJointMovement 9.302 → 8.905 rad (+4.27%), avgPathLength 1.888 → 1.712 m (+9.35%), still 12/12 pass with 0 collisions / 0 violations (details: `candidate/experiments/OPTIMIZATION_NOTES.md`).

## 4. Trade-Offs & Continuity

Trade-off: the extra clearance buffer to obstacles shrank from 12 mm to 8 mm and the vertical stroke from 100 mm to 50 mm; the collision check itself is unchanged and exact. I rejected faster options (dropping the post-release retreat, non-vertical entry into the grasp) because a measured 27.8 mm sideways drift below the module top would hit open jaws that only have 20 mm side clearance. Continuity: `node candidate/black-box/store.js summary` gives a fresh reader the limits, the debunked claims, the changes and the next actions in one page.

Fresh-chat test: the output of `node candidate/black-box/store.js summary` was given to a brand-new AI agent (Claude, no prior conversation context, instructed to read only that document) with three questions: max speedScale, cause of the Station A grasp failure, current barrier height / next action. It answered 3/3 correctly: it identified 1.0 as the cap and called the 0.80 limit false (BB-01/BB-02), diagnosed the failure as GRIPPER_SLIP_FAULT rather than IK and said not to rewrite `packages/` (BB-05/BB-06), and gave the 0.42 m barrier with the gripper-swap soak test as the first next action (BB-03/BB-20). Gaps it reported: no setup/run instructions for a new engineer, no date for the gripper swap, and unexplained abbreviations (REC-xx, MC-412, TCP, "lazy-roadmap"); these are good candidates for the next Black Box revision.
