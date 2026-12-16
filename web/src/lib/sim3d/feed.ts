/** Where a 3D view gets its shoppers: live from the store server, or a fixed window for an incident replay. */
import type { Backend } from '../api';
import type { Feed, Tag } from './engine';
import type { MotionActor, MotionFeedData } from './types';

type MotionFn = NonNullable<Backend['motion']>;

/** Live: polls the camera's motion tracks every second and keeps the store clock (server time). */
export class LiveFeed implements Feed {
  kind: string | null = null;
  /** false once the server said this camera has no 3D motion (a real camera, an older server). */
  available: boolean | null = null;
  private map = new Map<string, MotionActor>();
  private offset: number | null = null;
  private tagMap = new Map<number, Tag>();
  private timers: ReturnType<typeof setInterval>[] = [];
  private busy = false;

  constructor(
    private code: string,
    private motion: MotionFn,
    private detections?: Backend['detections'],
    private onAvailable?: (ok: boolean) => void,
  ) {}

  start() {
    void this.poll();
    this.timers.push(setInterval(() => void this.poll(), 1000));
    if (this.detections) {
      void this.pollTags();
      this.timers.push(setInterval(() => void this.pollTags(), 1500));
    }
    return this;
  }

  stop() {
    this.timers.forEach(clearInterval);
    this.timers = [];
  }

  now() {
    return Date.now() / 1000 + (this.offset ?? 0);
  }

  actors() {
    return this.map.values();
  }

  /** A person to outline red (followed customer). */
  focus: number | null = null;

  setFocus(id: number | null) {
    this.focus = id;
  }

  tags() {
    if (this.focus === null) return this.tagMap;
    const m = new Map(this.tagMap);
    m.set(this.focus, { ...m.get(this.focus), watch: true, note: 'following' });
    return m;
  }

  private async poll() {
    if (this.busy || (typeof document !== 'undefined' && document.visibilityState !== 'visible')) return;
    this.busy = true;
    const sent = Date.now() / 1000;
    try {
      const now = this.now();
      const d: MotionFeedData = await this.motion(this.code, { from: now - 1, to: now + 10, have: [...this.map.keys()] });
      const got = Date.now() / 1000;
      const off = d.now - (sent + got) / 2;
      // smooth the clock, but jump when it is far off (first answer, a sleeping tab)
      this.offset = this.offset === null || Math.abs(off - this.offset) > 0.5 ? off : this.offset * 0.85 + off * 0.15;
      this.kind = d.kind;
      for (const a of d.actors) if (a.frames) this.map.set(a.key, a);
      const t = this.now();
      for (const [k, a] of this.map) if (a.t1 < t - 3) this.map.delete(k);
      if (this.available !== true) {
        this.available = true;
        this.onAvailable?.(true);
      }
    } catch {
      if (this.available === null) {
        this.available = false;
        this.onAvailable?.(false);
        this.stop();
      }
    } finally {
      this.busy = false;
    }
  }

  private async pollTags() {
    if (typeof document !== 'undefined' && document.visibilityState !== 'visible') return;
    try {
      const d = await this.detections!(this.code);
      const m = new Map<number, Tag>();
      for (const p of d.scene?.people ?? []) if (p.visitor || p.watch) m.set(p.id, { visitor: p.visitor, watch: p.watch });
      this.tagMap = m;
    } catch {
      /* tags are optional */
    }
  }
}

/** Replay: the shoppers around an event, looped (from..to, unix seconds). */
export class ReplayFeed implements Feed {
  kind: string | null = null;
  list: MotionActor[] = [];
  private t0 = performance.now();
  paused = false;
  private pausedAt = 0;

  /** The incident's person, outlined red. */
  focus: number | null = null;

  constructor(public from: number, public to: number) {}

  async load(code: string, motion: MotionFn) {
    const d = await motion(code, { from: this.from, to: this.to });
    this.list = d.actors.filter((a) => a.frames?.length);
    this.kind = d.kind;
    return this.list.length > 0;
  }

  /** Seconds since `from`, looping. */
  position() {
    const span = this.to - this.from;
    const el = ((this.paused ? this.pausedAt : performance.now()) - this.t0) / 1000;
    return ((el % span) + span) % span;
  }

  seek(sec: number) {
    const ref = this.paused ? this.pausedAt : performance.now();
    this.t0 = ref - sec * 1000;
  }

  togglePause() {
    if (this.paused) {
      this.t0 += performance.now() - this.pausedAt;
      this.paused = false;
    } else {
      this.pausedAt = performance.now();
      this.paused = true;
    }
  }

  now() {
    return this.from + this.position();
  }

  actors() {
    return this.list;
  }

  tags() {
    return new Map<number, Tag>(this.focus !== null ? [[this.focus, { watch: true, note: 'this alert' }]] : []);
  }
}
