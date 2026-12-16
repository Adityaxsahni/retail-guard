/** What GET /api/cameras/{code}/motion returns (edge/sim.py Actor.motion()). */

/** One sample: root x, root y (sim image pixels), left wrist (l, f, y), right wrist (l, f, y), walk phase or -1. */
export type MotionSample = [number, number, number, number, number, number, number, number, number];

/** [t0, t1, wrist keypoint ids, name, rgb colour, item id]: a product (one wrist) or garment (two) in hand. */
export type HeldItem = [number, number, number[], string, [number, number, number], number];

export interface MotionActor {
  key: string;
  id: number;
  t0: number;
  t1: number;
  fps: number;
  body: { h: number; theta: number; k: number; w: number };
  /** Who this is (the same person looks the same on every camera). */
  look: number;
  shirt: [number, number, number];
  /** [where, name]: 11 / 12 = bag on the left / right hip, 9 / 10 = carried in that hand. */
  bag: [number, string] | null;
  items: HeldItem[];
  watch: boolean;
  /** Left out when the caller already has them (`have`). */
  frames?: MotionSample[];
}

export interface MotionFeedData {
  camera: string;
  kind: string;
  now: number;
  w: number;
  h: number;
  actors: MotionActor[];
}

/** GET /api/sim/journeys: one shopper's path across the cameras. */
export interface Journey {
  track_id: number;
  customer_code: string | null;
  identity: number;
  start: number;
  end: number;
  path: { camera: string; t0: number; t1: number }[];
}

export interface JourneyList {
  now: number;
  journeys: Journey[];
}
