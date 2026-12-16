/**
 * The simulated shopper's skeleton, ported from edge/synth.py Body.pose() so the 3D view draws exactly the body
 * the camera worker classifies. Keep the two in step.
 *
 * Joints are COCO-17 in the body's own frame: l = the person's left, f = forward, y = down, in units of the
 * body height h (hip centre = origin).
 */
import type { MotionActor, MotionSample } from './types';

export const SH_Y = -0.3;
export const NOSE_Y = -0.42;
export const KNEE_Y = 0.24;
export const ANK_Y = 0.47;
const SH_W = 0.11;
const HIP_W = 0.07;
const UPPER = 0.165;
const FORE = 0.155;

export type V3 = [number, number, number];

function sub(a: V3, b: V3): V3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}
function add(a: V3, b: V3): V3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}
function mul(a: V3, s: number): V3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}
function dot(a: V3, b: V3) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
function norm(a: V3) {
  return Math.hypot(a[0], a[1], a[2]);
}

/** 2-link IK, as Body.arm(): -> [elbow, wrist]. */
function arm(sh: V3, wr: V3, k: number): [V3, V3] {
  const a = UPPER * k;
  const b = FORE * k;
  let d = sub(wr, sh);
  let n = norm(d);
  if (n > (a + b) * 0.995) {
    wr = add(sh, mul(d, ((a + b) * 0.995) / n));
    d = sub(wr, sh);
    n = (a + b) * 0.995;
  }
  n = Math.max(n, 1e-4);
  const u = mul(d, 1 / n);
  const x = (a * a - b * b + n * n) / (2 * n);
  const hgt = Math.sqrt(Math.max(a * a - x * x, 0));
  let bend: V3 = [Math.sign(sh[0]) * 0.6, -0.5, 0.6];
  bend = sub(bend, mul(u, dot(bend, u)));
  const bn = norm(bend);
  bend = bn > 1e-5 ? mul(bend, 1 / bn) : [0, 0, 1];
  return [add(add(sh, mul(u, x)), mul(bend, hgt)), wr];
}

/** -> 17 joints (l, f, y) in body units, as Body.pose() before its projection to the image. */
export function pose(body: MotionActor['body'], wL: V3, wR: V3, walkPhase: number | null, lean = 0): V3[] {
  const { k, w } = body;
  const P: V3[] = Array.from({ length: 17 }, () => [0, 0, 0] as V3);
  P[5] = [SH_W * w, lean, SH_Y];
  P[6] = [-SH_W * w, lean, SH_Y];
  P[11] = [HIP_W * w, 0, 0];
  P[12] = [-HIP_W * w, 0, 0];
  P[0] = [0, 0.05 + lean, NOSE_Y];
  P[1] = [0.02, 0.04 + lean, NOSE_Y - 0.02];
  P[2] = [-0.02, 0.04 + lean, NOSE_Y - 0.02];
  P[3] = [0.045, lean, NOSE_Y - 0.01];
  P[4] = [-0.045, lean, NOSE_Y - 0.01];
  [P[7], P[9]] = arm(P[5], add(wL, [0, lean, 0]), k);
  [P[8], P[10]] = arm(P[6], add(wR, [0, lean, 0]), k);
  const sw = walkPhase === null ? 0 : Math.sin(walkPhase);
  for (const [side, hp, kn, an] of [
    [1, 11, 13, 15],
    [-1, 12, 14, 16],
  ] as const) {
    const s = sw * side;
    P[kn] = [P[hp][0], 0.08 * s * k, KNEE_Y * k];
    P[an] = [P[hp][0], 0.16 * s * k - 0.02, ANK_Y * k - 0.03 * Math.max(0, s)];
  }
  if (walkPhase !== null) {
    P[9][1] -= 0.05 * sw;
    P[10][1] += 0.05 * sw;
  }
  return P;
}

/** Catmull-Rom through four samples. */
function cr(p0: number, p1: number, p2: number, p3: number, t: number) {
  const t2 = t * t;
  const t3 = t2 * t;
  return 0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3);
}

export interface ActorState {
  root: [number, number];
  wL: V3;
  wR: V3;
  phase: number | null;
}

/** The actor at time t (unix s), smoothly between its samples; null outside its visit. */
export function sampleAt(a: MotionActor, t: number): ActorState | null {
  const f = a.frames;
  if (!f || !f.length || t < a.t0 || t > a.t1) return null;
  const x = (t - a.t0) * a.fps;
  const i = Math.min(Math.floor(x), f.length - 1);
  const u = Math.min(Math.max(x - i, 0), 1);
  const at = (j: number) => f[Math.max(0, Math.min(f.length - 1, j))];
  const s0 = at(i - 1);
  const s1 = at(i);
  const s2 = at(i + 1);
  const s3 = at(i + 2);
  const v = (c: number) => cr(s0[c], s1[c], s2[c], s3[c], u);
  let phase: number | null = null;
  if (s1[8] >= 0 && s2[8] >= 0) phase = s1[8] + (s2[8] - s1[8]) * u;
  else if (s1[8] >= 0 && u < 0.5) phase = s1[8];
  else if (s2[8] >= 0 && u >= 0.5) phase = s2[8];
  // a walk -> act boundary: Catmull-Rom would overshoot a stop, so roots use linear steps there
  const linear = (s1[8] >= 0) !== (s2[8] >= 0) || (s0[8] >= 0) !== (s3[8] >= 0);
  const r = (c: number) => (linear ? s1[c] + (s2[c] - s1[c]) * u : v(c));
  return { root: [r(0), r(1)], wL: [v(2), v(3), v(4)], wR: [v(5), v(6), v(7)], phase };
}

export type { MotionSample };

/**
 * A natural walk for the 3D view only (the camera worker keeps the simulator's simple legs): hips swing the
 * thighs, knees bend through the swing, the pelvis bobs so the standing foot stays on the floor, and the arms
 * swing against the legs. `phase` is the stride phase (one full cycle = two steps).
 */
export function walkPose(body: MotionActor['body'], wL: V3, wR: V3, phase: number): V3[] {
  const s = Math.sin(phase);
  const swing = 0.06;
  // arms swing opposite to the leg on the same side, elbows a little bent
  const aL: V3 = [wL[0], wL[1] - swing * s + 0.02, wL[2] - 0.01];
  const aR: V3 = [wR[0], wR[1] + swing * s + 0.02, wR[2] - 0.01];
  const P = pose(body, aL, aR, null);
  const k = body.k;
  const thigh = KNEE_Y * k;
  const shin = (ANK_Y - KNEE_Y) * k;
  let low = -Infinity;
  for (const [side, hp, kn, an] of [
    [1, 11, 13, 15],
    [-1, 12, 14, 16],
  ] as const) {
    const ph = side === 1 ? phase : phase + Math.PI;
    const a = 0.36 * Math.sin(ph);                                    // thigh forward (+) / back
    const b = 0.08 + 0.75 * Math.pow(Math.max(0, Math.cos(ph)), 1.6);  // knee bend, most while the leg swings
    const h = P[hp];
    P[kn] = [h[0], h[1] + thigh * Math.sin(a), h[2] + thigh * Math.cos(a)];
    P[an] = [h[0], P[kn][1] + shin * Math.sin(a - b), P[kn][2] + shin * Math.cos(a - b)];
    low = Math.max(low, P[an][2]);
  }
  const drop = ANK_Y * k - low;     // >0: legs are bent, the whole body sits a little lower
  for (const p of P) p[2] += drop;
  return P;
}
