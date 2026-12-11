/**
 * PROJECT ATLAS — Candidate Mission Controller (Level 1)
 *
 * Pick EM-01 (or whichever object the destination targets) from its station and
 * place it on the destination station, using only poses read from the environment.
 *
 * Strategy (see candidate/strategies/pathPlanner.js):
 *   1. Plan every motion with side-effect-free tools (solveIK / checkCollision) and
 *      only execute `moveJoints` on segments that already passed the same swept
 *      collision check the simulator uses, so no command is ever rejected.
 *   2. Free-space transfers use a lazily-validated roadmap around the robot base;
 *      approaches/retreats are straight vertical lines.
 *   3. Grasp is verified with closeGripper() + inspectGripper(); GRIPPER_SLIP_FAULT
 *      is handled by reopening and retrying (bounded).
 *   4. Sensor noise: once the module is held its pose is reported exactly, so the
 *      true module-to-TCP offset is measured and cancelled at release time.
 *
 * Pure and deterministic: no fs, no randomness, no wall clock.
 *
 * @param {ReturnType<import('../../packages/robot-tools/index.js').createRobotTools>} tools
 * @param {{ scenarioId?: string, seed?: number }} [context]
 */
import { createPlanner, canonicalGraspYaw } from '../strategies/pathPlanner.js';

const SETTINGS = Object.freeze({
  speedScale: 1.0, // must stay within [0.05, 1.0]
  // Vertical approach/exit height above the grasp / release TCP point (m). Half the
  // module height (40 mm) + 20 mm, so the jaws start/finish their vertical stroke
  // fully above the module top.
  approachHeight: 0.05,
  // Station guard: while the jaws are below the module top (+ guardZClearance), the TCP
  // must stay within the jaw side clearance of the vertical line through the grasp /
  // release point: (openWidth - module width) / 2 - guardSideMargin (= 15 mm for
  // 110 mm jaws around a 70 mm module), so open jaws never sweep into the module.
  guardZClearance: 0.01,
  guardSideMargin: 0.005,
  releaseGap: 0.006, // module bottom clearance above the platform at release (m) — well under 45 mm
  maxGraspAttempts: 3,
  routeMargins: [0.008, 0.005, 0], // try generous clearance first, fall back to the exact check
});

class MissionError extends Error {
  constructor(stage, message, details = null) {
    super(`[${stage}] ${message}`);
    this.stage = stage;
    this.details = details;
  }
}

export async function runMission(tools, context = {}) {
  const planner = createPlanner(tools, { speedScale: SETTINGS.speedScale });
  const env = tools.scanEnvironment().data;
  const log = [];
  const plannedTcpPath = [];

  const execute = (stage, targets) => {
    for (const q of targets) {
      const res = tools.moveJoints(q, { speedScale: SETTINGS.speedScale });
      if (!res.ok) throw new MissionError(stage, `moveJoints failed: ${res.code} ${res.message}`, res.details);
      plannedTcpPath.push(res.data.tcpPosition);
    }
    log.push(`${stage}: ${targets.length} move(s)`);
  };

  /** Plan (without executing) a free-space route; returns { qs, margin } (qs excludes start). */
  const planRoute = (stage, startQ, goalQ, yaw) => {
    for (const margin of SETTINGS.routeMargins) {
      planner.cfg.routeMargin = margin;
      const qs = planner.planRoute(startQ, goalQ, yaw, env);
      if (qs) return { qs, margin };
    }
    throw new MissionError(stage, 'No collision-free route found.');
  };

  /** Plan (without executing) a straight top-down line; returns joint targets excluding start. */
  const planLine = (stage, startQ, position, yaw) => {
    const qs = planner.planLine(startQ, position, yaw, 0);
    if (!qs) throw new MissionError(stage, `No collision-free straight approach to [${position.map((v) => v.toFixed(3))}].`);
    return qs;
  };

  const lineTo = (stage, position, yaw) => execute(stage, planLine(stage, tools.getJointPositions().data, position, yaw));

  /** Vertical-entry guard above a station TCP point, sized from the jaw and module geometry. */
  const guardAt = (pos, moduleSize) => ({
    xy: [pos[0], pos[1]],
    zTop: pos[2] + moduleSize[2] / 2 + SETTINGS.guardZClearance,
    radius: Math.max(
      0.002,
      (tools.getRobotSpec().gripper.openWidth - Math.max(moduleSize[0], moduleSize[1])) / 2 - SETTINGS.guardSideMargin
    ),
  });

  /** Merge a fully planned phase into as few safe moves as possible, then execute it. */
  const executePhase = (stage, startQ, waypoints, guards, margin) => {
    const merged = planner.smoothPhase([startQ, ...waypoints], { guards, margin });
    execute(stage, merged);
  };

  const solveOrFail = (stage, position, yaw, seed) => {
    const q = planner.solveTopDown(position, yaw, seed);
    if (!q) throw new MissionError(stage, `Pose [${position.map((v) => v.toFixed(3))}] is unreachable.`);
    if (!planner.configClear(q, 0)) throw new MissionError(stage, 'Target pose is in collision.');
    return q;
  };

  try {
    const dest = env.destination;
    const targetId = dest.targetObjectId;
    const measured = tools.getObjectPose(targetId);
    if (!measured.ok) throw new MissionError('scan', `Cannot read pose of "${targetId}": ${measured.message}`);
    const obj = measured.data;
    const yaw = canonicalGraspYaw(obj.yaw);

    // --- Pick -------------------------------------------------------------
    const graspPos = [...obj.position];
    const preGraspPos = [graspPos[0], graspPos[1], graspPos[2] + SETTINGS.approachHeight];
    const q0 = tools.getJointPositions().data;
    const preGraspQ = solveOrFail('pre-grasp', preGraspPos, yaw, q0);
    const toSource = planRoute('transit-to-source', q0, preGraspQ, yaw);
    const descend = planLine('descend-to-grasp', preGraspQ, graspPos, yaw);
    executePhase('pick-approach', q0, [...toSource.qs, ...descend], [guardAt(graspPos, obj.size)], toSource.margin);

    let grasped = false;
    for (let attempt = 1; attempt <= SETTINGS.maxGraspAttempts && !grasped; attempt++) {
      const res = tools.closeGripper();
      const grip = tools.inspectGripper().data;
      if (res.ok && grip.holdingObjectId === targetId) {
        grasped = true;
        log.push(`grasp: OK on attempt ${attempt} (quality=${grip.graspQuality})`);
      } else if (res.code === 'GRIPPER_SLIP_FAULT') {
        log.push(`grasp: GRIPPER_SLIP_FAULT on attempt ${attempt}, reopening and retrying`);
        const open = tools.openGripper();
        if (!open.ok) throw new MissionError('grasp', `openGripper failed after slip: ${open.code}`);
      } else {
        throw new MissionError('grasp', `closeGripper failed: ${res.code} ${res.message || ''}`, res.details);
      }
    }
    if (!grasped) throw new MissionError('grasp', `Could not secure "${targetId}" after ${SETTINGS.maxGraspAttempts} attempts.`);

    // --- Measure true carried offset (held object poses are noise-free) -----
    const held = tools.getObjectPose(targetId).data;
    const tcp = tools.getEndEffectorPose().data.position;
    const offset = [0, 1, 2].map((i) => held.position[i] - tcp[i]);
    const halfHeight = held.size[2] / 2;

    // --- Place ------------------------------------------------------------
    // All place-phase planning happens while holding the module, so every check
    // includes the carried box.
    const qGrasp = tools.getJointPositions().data;
    const lift = planLine('lift', qGrasp, [tcp[0], tcp[1], tcp[2] + SETTINGS.approachHeight], yaw);
    const liftQ = lift[lift.length - 1];
    // TCP target such that the module centre lands on the destination centre.
    const releaseCenterZ = dest.surfaceZ + halfHeight + SETTINGS.releaseGap;
    const releasePos = [
      dest.position[0] - offset[0],
      dest.position[1] - offset[1],
      releaseCenterZ - offset[2],
    ];
    const preReleasePos = [releasePos[0], releasePos[1], releasePos[2] + SETTINGS.approachHeight];
    const preReleaseQ = solveOrFail('pre-release', preReleasePos, yaw, liftQ);
    const transfer = planRoute('transfer', liftQ, preReleaseQ, yaw);
    const lower = planLine('descend-to-release', preReleaseQ, releasePos, yaw);
    executePhase(
      'transfer',
      qGrasp,
      [...lift, ...transfer.qs, ...lower],
      [guardAt(tcp, held.size), guardAt(releasePos, held.size)],
      transfer.margin
    );

    const release = tools.openGripper();
    if (!release.ok) throw new MissionError('release', `openGripper failed: ${release.code} ${release.message}`);
    log.push(`release: dropHeight=${release.data.dropHeight} m`);

    const after = tools.getEndEffectorPose().data.position;
    lineTo('retreat', [after[0], after[1], after[2] + SETTINGS.approachHeight], yaw);

    tools.setPlannedPath(plannedTcpPath);
    const status = tools.getMissionStatus().data;
    return {
      controller: 'lazy-roadmap-v1',
      scenarioId: env.scenarioId,
      seed: context.seed ?? env.seed,
      success: status.success,
      log,
      missionStatus: status,
    };
  } catch (err) {
    // Fail safe: stop issuing motion, report what happened.
    if (plannedTcpPath.length) tools.setPlannedPath(plannedTcpPath);
    return {
      controller: 'lazy-roadmap-v1',
      scenarioId: env.scenarioId,
      seed: context.seed ?? env.seed,
      success: false,
      error: err.message,
      stage: err.stage ?? null,
      log,
      missionStatus: tools.getMissionStatus().data,
    };
  }
}

export default runMission;
