/**
 * PROJECT ATLAS — Collision-aware motion planning helpers for the ATLAS-6R.
 *
 * Everything here is pure planning: it only calls side-effect-free tools
 * (`solveIK`, `computeFK`, `checkCollision`), so the simulation clock and the
 * collision / violation counters never change while we search for a route.
 *
 * Key fact this module relies on: `checkCollision({ fromJoints, toJoints })` with
 * `safetyMargin: 0` runs the exact same swept check (same sampling, same scene,
 * same held object) as `moveJoints`. A segment approved here therefore cannot
 * be rejected at execution time. A positive margin is only ever stricter.
 *
 * Deterministic: no randomness, no wall-clock dependence; all candidate sets are
 * generated and visited in a fixed order.
 */

const TWO_PI = Math.PI * 2;

/** Wrap an angle into (-PI, PI]. */
export function wrapAngle(a) {
  let x = a % TWO_PI;
  if (x <= -Math.PI) x += TWO_PI;
  if (x > Math.PI) x -= TWO_PI;
  return x;
}

/**
 * The module is a square box, so a grasp yaw is equivalent modulo PI/2.
 * Pick the equivalent yaw in [-PI/4, PI/4] to keep the gripper twist (J6) small.
 */
export function canonicalGraspYaw(objectYaw) {
  const q = Math.PI / 2;
  let y = wrapAngle(objectYaw);
  while (y > q / 2) y -= q;
  while (y < -q / 2) y += q;
  return y;
}

/**
 * Execution time (s) of a joint-space move. Mirrors the simulator's timing model
 * (packages/robot-model/index.js computeJointMoveDuration): per joint a triangular or
 * trapezoidal velocity profile, the slowest joint governs, plus fixed per-command
 * overhead. Because short moves are acceleration-limited, this correctly makes
 * many small hops more expensive than one longer move. Used as edge cost.
 */
export function moveCost(spec, from, to, speedScale) {
  let t = 0;
  for (let i = 0; i < 6; i++) {
    const dq = Math.abs(to[i] - from[i]);
    if (dq < 1e-9) continue;
    const v = spec.joints[i].maxVelocity * speedScale;
    const a = spec.joints[i].maxAcceleration * speedScale;
    const ti = dq <= (v * v) / a ? 2 * Math.sqrt(dq / a) : dq / v + v / a;
    if (ti > t) t = ti;
  }
  return t + spec.timing.moveCommandOverhead;
}

/** Create a planner bound to a robot tool set. */
export function createPlanner(tools, options = {}) {
  const spec = tools.getRobotSpec();
  const cfg = {
    speedScale: options.speedScale ?? 1.0,
    routeMargin: options.routeMargin ?? 0.012, // extra clearance for free-space transfer edges (m)
    lineStep: options.lineStep ?? 0.02, // Cartesian step for straight-line approaches (m)
    maxSearchIterations: options.maxSearchIterations ?? 400,
    terminalLinks: options.terminalLinks ?? 40, // roadmap nodes each route end connects to
  };

  const cost = (a, b) => moveCost(spec, a, b, cfg.speedScale);

  /** Top-down IK at `position` with jaw `yaw`, choosing the valid branch closest to `seed`. */
  function solveTopDown(position, yaw, seed) {
    const res = tools.solveIK(tools.createTopDownPose(position, yaw), { seedJoints: seed });
    if (!res.ok) return null;
    // allSolutions is sorted by distance to seed; the solver only returns in-limit branches.
    const sols = res.data.allSolutions || [];
    return sols.length ? sols[0].joints : res.data.joints;
  }

  function configClear(q, margin) {
    const r = tools.checkCollision(q, { safetyMargin: margin });
    return r.ok && !r.data.colliding;
  }

  function segmentClear(from, to, margin) {
    const r = tools.checkCollision({ fromJoints: from, toJoints: to }, { safetyMargin: margin });
    return r.ok && !r.data.colliding;
  }

  function tcpOf(q) {
    return tools.computeFK(q).data.tcp.position;
  }

  /**
   * Plan a straight vertical/Cartesian approach from `fromJoints` to `toPos`
   * (top-down, fixed yaw). Tries one joint move first; if the interpolated arm
   * swings into something, falls back to small IK-seeded Cartesian steps.
   * Returns an array of joint targets (excluding the start) or null.
   */
  function planLine(fromJoints, toPos, yaw, margin = 0) {
    const goal = solveTopDown(toPos, yaw, fromJoints);
    if (!goal || !configClear(goal, margin)) return null;
    if (segmentClear(fromJoints, goal, margin)) return [goal];

    const start = tcpOf(fromJoints);
    const dist = Math.hypot(toPos[0] - start[0], toPos[1] - start[1], toPos[2] - start[2]);
    const steps = Math.max(2, Math.ceil(dist / cfg.lineStep));
    const out = [];
    let prev = fromJoints;
    for (let k = 1; k <= steps; k++) {
      const u = k / steps;
      const p = [0, 1, 2].map((i) => start[i] + (toPos[i] - start[i]) * u);
      const q = solveTopDown(p, yaw, prev);
      if (!q || !segmentClear(prev, q, margin)) return null;
      out.push(q);
      prev = q;
    }
    return out;
  }

  /**
   * Generate free-space roadmap nodes on a cylindrical grid around the robot base,
   * spanning the arc between start and goal (short way round, plus a margin),
   * with radii/heights chosen from the workspace and the scanned obstacles.
   */
  function buildNodes(startQ, goalQ, yaw, env) {
    const ps = tcpOf(startQ);
    const pg = tcpOf(goalQ);
    const thS = Math.atan2(ps[1], ps[0]);
    const dTh = wrapAngle(Math.atan2(pg[1], pg[0]) - thS);
    const ext = 0.35; // rad beyond each end of the arc
    const lo = Math.min(0, dTh) - ext;
    const hi = Math.max(0, dTh) + ext;
    const nTh = Math.max(7, Math.ceil((hi - lo) / 0.14) + 1);

    const ws = env.workspace;
    // Heights: regular levels plus "just above each obstacle top" levels.
    const tops = (env.obstacles || []).map((o) =>
      o.type === 'cylinder' ? o.position[2] + o.height / 2 : o.position[2] + (o.size?.[2] ?? 0) / 2
    );
    const zSet = new Set();
    for (let z = 0.15; z <= Math.min(1.0, ws.zMax - 0.12); z += 0.1) zSet.add(Number(z.toFixed(3)));
    for (const t of tops) for (const dz of [0.18, 0.26]) {
      const z = t + dz;
      if (z <= ws.zMax - 0.1) zSet.add(Number(z.toFixed(3)));
    }
    const zs = [...zSet].sort((a, b) => a - b);
    const rs = [];
    for (let r = 0.24; r <= 0.8; r += 0.07) rs.push(Number(r.toFixed(3)));

    const nodes = [];
    for (let i = 0; i < nTh; i++) {
      const th = thS + lo + ((hi - lo) * i) / (nTh - 1);
      for (let j = 0; j < rs.length; j++) {
        for (let k = 0; k < zs.length; k++) {
          const p = [rs[j] * Math.cos(th), rs[j] * Math.sin(th), zs[k]];
          if (p[0] < ws.xMin + 0.05 || p[0] > ws.xMax - 0.05 || p[1] < ws.yMin + 0.05 || p[1] > ws.yMax - 0.05) continue;
          const q = solveTopDown(p, yaw, startQ);
          if (!q || !configClear(q, cfg.routeMargin)) continue;
          nodes.push({ q, idx: [i, j, k] });
        }
      }
    }
    return nodes;
  }

  /** A* over the given graph (adjacency built lazily), skipping edges known to be blocked. */
  function shortestPath(nodes, neighbors, blocked, startId, goalId) {
    const n = nodes.length;
    const g = new Float64Array(n).fill(Infinity);
    const prev = new Int32Array(n).fill(-1);
    const closed = new Uint8Array(n);
    const h = (i) => cost(nodes[i].q, nodes[goalId].q) - spec.timing.moveCommandOverhead;
    // Small binary heap of [f, id].
    const heap = [];
    const push = (f, id) => {
      heap.push([f, id]);
      let c = heap.length - 1;
      while (c > 0) {
        const p = (c - 1) >> 1;
        if (heap[p][0] < heap[c][0] || (heap[p][0] === heap[c][0] && heap[p][1] <= heap[c][1])) break;
        [heap[p], heap[c]] = [heap[c], heap[p]];
        c = p;
      }
    };
    const pop = () => {
      const top = heap[0];
      const last = heap.pop();
      if (heap.length) {
        heap[0] = last;
        let c = 0;
        for (;;) {
          const l = 2 * c + 1;
          const r = l + 1;
          let m = c;
          const less = (a, b) => heap[a][0] < heap[b][0] || (heap[a][0] === heap[b][0] && heap[a][1] < heap[b][1]);
          if (l < heap.length && less(l, m)) m = l;
          if (r < heap.length && less(r, m)) m = r;
          if (m === c) break;
          [heap[m], heap[c]] = [heap[c], heap[m]];
          c = m;
        }
      }
      return top;
    };

    g[startId] = 0;
    push(h(startId), startId);
    while (heap.length) {
      const [, u] = pop();
      if (closed[u]) continue;
      closed[u] = 1;
      if (u === goalId) break;
      for (const v of neighbors(u)) {
        if (closed[v] || blocked.has(edgeKey(u, v))) continue;
        const nd = g[u] + cost(nodes[u].q, nodes[v].q);
        if (nd < g[v]) {
          g[v] = nd;
          prev[v] = u;
          push(nd + h(v), v);
        }
      }
    }
    if (!Number.isFinite(g[goalId])) return null;
    const path = [];
    for (let c = goalId; c !== -1; c = prev[c]) path.push(c);
    return path.reverse();
  }

  function edgeKey(a, b) {
    return a < b ? `${a}:${b}` : `${b}:${a}`;
  }

  /** Remove redundant intermediate waypoints when a direct segment is also clear. */
  function shortcut(path, margin) {
    const out = [path[0]];
    let i = 0;
    while (i < path.length - 1) {
      let j = path.length - 1;
      while (j > i + 1 && !segmentClear(path[i], path[j], margin)) j--;
      out.push(path[j]);
      i = j;
    }
    return out;
  }

  /**
   * Plan a collision-free joint-space route from `startQ` to `goalQ` through free
   * space, using a lazily-validated roadmap (Lazy shortest path): find the cheapest
   * path assuming all edges are free, verify its edges with swept collision checks,
   * block the ones that fail, and repeat. Returns joint targets (excluding start) or null.
   */
  function planRoute(startQ, goalQ, yaw, env) {
    const margin = cfg.routeMargin;
    if (segmentClear(startQ, goalQ, margin)) return [goalQ];

    const grid = buildNodes(startQ, goalQ, yaw, env);
    const nodes = [{ q: startQ, idx: null }, { q: goalQ, idx: null }, ...grid];
    const START = 0;
    const GOAL = 1;

    // Start/goal connect to their K cheapest grid nodes, validated eagerly (this avoids
    // one full graph search per blocked start/goal edge). Grid nodes connect to cells
    // within 2 steps on every axis and are validated lazily.
    const verified = new Set();
    const terminalLinks = (term) => {
      const ranked = [];
      for (let i = 2; i < nodes.length; i++) ranked.push([cost(nodes[term].q, nodes[i].q), i]);
      ranked.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
      const out = [];
      for (const [, i] of ranked.slice(0, cfg.terminalLinks)) {
        if (segmentClear(nodes[term].q, nodes[i].q, margin)) {
          out.push(i);
          verified.add(edgeKey(term, i));
        }
      }
      return out;
    };
    const startLinks = new Set(terminalLinks(START));
    const goalLinks = new Set(terminalLinks(GOAL));
    if (!startLinks.size || !goalLinks.size) return null;

    const byIdx = new Map(grid.map((nd, i) => [nd.idx.join(','), i + 2]));
    const neighborCache = new Map();
    const neighbors = (u) => {
      if (neighborCache.has(u)) return neighborCache.get(u);
      let list;
      if (u === START) {
        list = [...startLinks];
      } else if (u === GOAL) {
        list = [...goalLinks];
      } else {
        list = [];
        if (startLinks.has(u)) list.push(START);
        if (goalLinks.has(u)) list.push(GOAL);
        const [a, b, c] = nodes[u].idx;
        for (let da = -2; da <= 2; da++) for (let db = -2; db <= 2; db++) for (let dc = -2; dc <= 2; dc++) {
          if (!da && !db && !dc) continue;
          const id = byIdx.get(`${a + da},${b + db},${c + dc}`);
          if (id !== undefined) list.push(id);
        }
      }
      neighborCache.set(u, list);
      return list;
    };

    const blocked = new Set();
    blocked.add(edgeKey(START, GOAL)); // already known blocked
    for (let it = 0; it < cfg.maxSearchIterations; it++) {
      const path = shortestPath(nodes, neighbors, blocked, START, GOAL);
      if (!path) return null;
      let allClear = true;
      for (let s = 0; s < path.length - 1; s++) {
        const key = edgeKey(path[s], path[s + 1]);
        if (verified.has(key)) continue;
        if (segmentClear(nodes[path[s]].q, nodes[path[s + 1]].q, margin)) {
          verified.add(key);
        } else {
          blocked.add(key);
          allClear = false;
          break;
        }
      }
      if (allClear) {
        const qs = shortcut(path.map((id) => nodes[id].q), margin);
        return qs.slice(1);
      }
    }
    return null;
  }

  /**
   * True if every sampled TCP point of the joint-space segment a→b that lies inside a
   * guard zone (below `zTop`) stays within `radius` of the guard's vertical axis.
   * Guards keep the jaws / carried module moving vertically near a station.
   */
  function respectsGuards(a, b, guards) {
    if (!guards.length) return true;
    let dq = 0;
    for (let i = 0; i < 6; i++) dq = Math.max(dq, Math.abs(b[i] - a[i]));
    const n = Math.max(8, Math.ceil(dq / 0.02));
    for (let k = 0; k <= n; k++) {
      const u = k / n;
      const p = tcpOf(a.map((v, i) => v + (b[i] - v) * u));
      for (const g of guards) {
        if (p[2] < g.zTop && Math.hypot(p[0] - g.xy[0], p[1] - g.xy[1]) > g.radius) return false;
      }
    }
    return true;
  }

  /**
   * Obstacle clearance test that ignores station platforms / table / self contacts:
   * scanned obstacles must keep `margin`, while station proximity (unavoidable when
   * picking or placing) is only required to pass the exact margin-0 check.
   */
  function obstacleClearance(a, b, margin) {
    if (margin <= 0) return true;
    let dq = 0;
    for (let i = 0; i < 6; i++) dq = Math.max(dq, Math.abs(b[i] - a[i]));
    const n = Math.max(2, Math.ceil(dq / 0.03));
    for (let k = 0; k <= n; k++) {
      const q = a.map((v, i) => v + (b[i] - v) * (k / n));
      const r = tools.checkCollision(q, { safetyMargin: margin });
      if (!r.ok) return false;
      for (const c of r.data.contacts) {
        const id = String(c.obstacle);
        if (id.startsWith('platform:') || id.startsWith('self:') || id === 'worktable_floor') continue;
        return false;
      }
    }
    return true;
  }

  /**
   * Merge a phase's waypoints (start, route, approach line) into as few moves as
   * possible. A shortcut a→b is accepted only if it passes the exact swept check,
   * keeps `margin` from scanned obstacles, and respects the vertical station guards.
   * Original consecutive waypoints are always kept as a fallback, so this never
   * makes a plan infeasible. Returns joint targets excluding the start.
   */
  function smoothPhase(qs, { guards = [], margin = cfg.routeMargin } = {}) {
    const ok = (a, b) => segmentClear(a, b, 0) && respectsGuards(a, b, guards) && obstacleClearance(a, b, margin);
    const out = [];
    let i = 0;
    while (i < qs.length - 1) {
      let j = qs.length - 1;
      while (j > i + 1 && !ok(qs[i], qs[j])) j--;
      out.push(qs[j]);
      i = j;
    }
    return out;
  }

  return { cfg, solveTopDown, configClear, segmentClear, tcpOf, planLine, planRoute, smoothPhase, cost };
}
