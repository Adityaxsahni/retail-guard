/**
 * One WebGL renderer for every 3D camera view on the page (phones allow only a few WebGL contexts). Each frame
 * it draws each visible view's store set with its shoppers, copies the picture into the view's own canvas, and
 * adds what a CCTV picture has: pixelated heads (as the edge box blurs them), sensor grain, vignette and the
 * recorder's time bar. Boxes, body keypoints and labels are drawn on top from the same 3D bodies, so they
 * follow people smoothly between detection frames.
 */
import * as THREE from 'three';

import { ANK_Y, pose, sampleAt, walkPose, type V3 } from './body';
import { Person, lookFor } from './person';
import type { MotionActor } from './types';
import { type Angle, buildSet, environment, floorAt, IMG_H, IMG_W, type StoreSet } from './world';

export interface Tag {
  visitor?: string | null;
  /** Outlined red. */
  watch?: boolean;
  /** Label text instead of "watch" (e.g. "this alert"). */
  note?: string;
}

export interface Feed {
  /** Section kind (entry, grocery, ...) once known. */
  kind: string | null;
  /** Store time to draw, unix seconds. */
  now(): number;
  actors(): Iterable<MotionActor>;
  /** Face-recognition tags by track id, from the latest detections. */
  tags(): Map<number, Tag>;
}

export interface OverlayLayers {
  boxes: boolean;
  body: boolean;
  labels: boolean;
}

export interface View {
  canvas: HTMLCanvasElement;
  feed: Feed;
  code: string;
  layers: () => OverlayLayers;
  compact: boolean;
  visible: boolean;
  /** Frames per second actually drawn (shown in the corner when `showFps`). */
  fps: number;
  showFps?: boolean;
  /** The recorder bar label, e.g. "REPLAY". */
  badge?: string;
  /** Which mounting point to draw from (default the wall camera). */
  angle?: Angle;
  // internal
  set?: StoreSet;
  setKind?: string;
  people?: Map<string, Shopper>;
  last?: number;
  frames?: number;
  fpsT?: number;
}

const COLOR = { person: '#f5c542', product: '#34d17a', bag: '#4aa8ff', watch: '#ff5a36' };
const BONES: [number, number][] = [
  [5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
];

// ------------------------------------------------------------------ a shopper in a view
class Shopper {
  person: Person;
  S: number;
  acts: [number, number][] = [];
  J = Array.from({ length: 17 }, () => new THREE.Vector3());
  bag: THREE.Group | null = null;
  strap: THREE.Mesh | null = null;
  items = new Map<number, THREE.Object3D>();
  floor = new THREE.Vector3();
  private tmp = new THREE.Vector3();
  private tmp2 = new THREE.Vector3();
  private speed: number | null = null;
  private stride = Math.random() * 6;
  private lastT: number | null = null;

  constructor(public a: MotionActor, private root: THREE.Object3D) {
    this.S = (1.7 * a.body.h) / 178;
    this.person = new Person(lookFor(a.look, a.shirt), this.S, a.body.w);
    root.add(this.person.group);
    // when the shopper stands still (acts), from the samples' walk phase (-1 = acting)
    const f = a.frames ?? [];
    let s: number | null = null;
    f.forEach((x, i) => {
      const t = a.t0 + i / a.fps;
      if (x[8] < 0 && s === null) s = t;
      if (x[8] >= 0 && s !== null) {
        this.acts.push([s, t]);
        s = null;
      }
    });
    if (s !== null) this.acts.push([s, a.t1 + 5]);
    if (a.bag) this.bag = makeBag(a.bag[1], this.S);
    if (this.bag) root.add(this.bag);
  }

  /** 0 while walking, 1 while acting, eased over ~0.8 s either side. */
  actWeight(t: number) {
    let w = 0;
    for (const [s, e] of this.acts) {
      const ramp = 0.8;
      if (t >= s - ramp && t <= e + ramp) {
        const x = t < s ? (t - (s - ramp)) / ramp : t > e ? 1 - (t - e) / ramp : 1;
        w = Math.max(w, x * x * (3 - 2 * x));
      }
    }
    return w;
  }

  update(t: number, cam: THREE.Camera, actZ: number) {
    const st = sampleAt(this.a, t);
    if (!st) return false;
    const { k, theta } = this.a.body;
    const h = this.a.body.h;
    floorAt(cam, st.root[0], st.root[1] + (ANK_Y * k + 0.035) * h, this.floor);
    // While acting, the shopper turns to face the shelf / scanner / till behind them and steps up to it.
    // (The simulator's flat picture has no depth: there "forward" is just sideways.)
    const w = this.actWeight(t);
    const tAct = Math.sign(theta || 1) * (Math.PI - 0.55);
    const yaw = theta + (tAct - theta) * w;
    this.floor.z += (actZ - this.floor.z) * w;
    // stride phase from how fast the feet actually move over the floor (a ~1.3 m stride), not the
    // simulator's fixed leg rate, so slow shoppers take slow steps
    let P: V3[];
    if (st.phase !== null && w < 0.98) {
      const nx = sampleAt(this.a, Math.min(t + 0.1, this.a.t1));
      if (nx) {
        floorAt(cam, nx.root[0], nx.root[1] + (ANK_Y * k + 0.035) * h, this.tmp);
        const v = this.tmp.distanceTo(floorAt(cam, st.root[0], st.root[1] + (ANK_Y * k + 0.035) * h, this.tmp2)) / 0.1;
        this.speed = this.speed === null ? v : this.speed * 0.9 + v * 0.1;
      }
      const dt = this.lastT === null ? 0 : Math.max(0, Math.min(0.2, t - this.lastT));
      this.stride += (dt * 2 * Math.PI * (this.speed ?? 0.8)) / (1.3 * this.S / 1.7);
      P = walkPose(this.a.body, st.wL as V3, st.wR as V3, this.stride);
    } else {
      P = pose(this.a.body, st.wL as V3, st.wR as V3, null);
    }
    this.lastT = t;
    const c = Math.cos(yaw);
    const s = Math.sin(yaw);
    const S = this.S;
    const hip = ANK_Y * k + 0.035;
    for (let i = 0; i < 17; i++) {
      const [l, f, y] = P[i];
      this.J[i].set(this.floor.x + (l * c + f * s) * S, (hip - y) * S, this.floor.z + (f * c - l * s) * S);
    }
    this.person.update(this.J, yaw);
    this.props(t, yaw);
    return true;
  }

  private props(t: number, yaw: number) {
    const J = this.J;
    const S = this.S;
    if (this.bag && this.a.bag) {
      const where = this.a.bag[0];
      if (where === 11 || where === 12) {
        // shoulder bag: hangs at the hip, strap to the same-side shoulder
        const hipC = new THREE.Vector3().addVectors(J[11], J[12]).multiplyScalar(0.5);
        const out = new THREE.Vector3().subVectors(J[where], hipC).normalize();
        this.bag.position.copy(J[where]).addScaledVector(out, 0.07 * S).add(new THREE.Vector3(0, -0.02 * S, 0));
        this.bag.rotation.set(0, yaw, 0);
        if (!this.strap) {
          this.strap = shadowed(new THREE.Mesh(new THREE.CylinderGeometry(0.006 * S, 0.006 * S, 1, 6), new THREE.MeshStandardMaterial({ color: '#2b2118', roughness: 0.6 })));
          this.root.add(this.strap);
        }
        const top = this.bag.position.clone().add(new THREE.Vector3(0, 0.07 * S, 0));
        const d = new THREE.Vector3().subVectors(J[where === 11 ? 5 : 6], top);
        this.strap.position.copy(top).addScaledVector(d, 0.5);
        this.strap.scale.set(1, d.length(), 1);
        this.strap.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize());
      } else {
        // basket / shopping bag carried in a hand
        this.bag.position.copy(J[where]).add(new THREE.Vector3(0, -0.02 * S, 0));
        this.bag.rotation.set(0, yaw, 0);
      }
    }
    const live = new Set<number>();
    for (const [t0, t1, wrists, , rgb, iid] of this.a.items) {
      if (t < t0 || t > t1) continue;
      live.add(iid);
      let o = this.items.get(iid);
      if (!o) {
        o = makeItem(wrists.length === 2, rgb, S);
        this.items.set(iid, o);
        this.root.add(o);
      }
      if (wrists.length === 2) {
        const a = J[wrists[0]];
        const b = J[wrists[1]];
        const across = new THREE.Vector3().subVectors(a, b);
        const wdt = Math.max(across.length() + 0.06 * S, 0.12 * S);
        across.normalize();
        const up = new THREE.Vector3(0, 1, 0);
        const n = new THREE.Vector3().crossVectors(across, up).normalize();
        o.position.addVectors(a, b).multiplyScalar(0.5).add(new THREE.Vector3(0, -0.15 * S, 0));
        o.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(across, up, n));
        o.scale.set(wdt, 1, 1);
      } else {
        const wr = J[wrists[0]];
        const el = J[wrists[0] - 2];
        const d = new THREE.Vector3().subVectors(wr, el).normalize();
        o.position.copy(wr).addScaledVector(d, 0.045 * S);
        o.rotation.set(0, yaw, 0);
      }
    }
    for (const [id, o] of this.items)
      if (!live.has(id)) {
        o.removeFromParent();
        disposeTree(o);
        this.items.delete(id);
      }
  }

  dispose() {
    this.person.dispose();
    for (const o of [this.bag, this.strap]) {
      if (!o) continue;
      o.removeFromParent();
      disposeTree(o);
    }
    this.items.forEach((o) => {
      o.removeFromParent();
      disposeTree(o);
    });
  }
}

function disposeTree(o: THREE.Object3D) {
  o.traverse((x) => {
    const m = x as THREE.Mesh;
    if (m.isMesh) {
      m.geometry.dispose();
      (m.material as THREE.Material).dispose();
    }
  });
}

function shadowed<T extends THREE.Object3D>(o: T) {
  o.traverse((x) => {
    x.castShadow = true;
    x.receiveShadow = true;
  });
  return o;
}

function makeBag(name: string, S: number) {
  const g = new THREE.Group();
  if (name === 'basket') {
    const red = new THREE.MeshStandardMaterial({ color: '#c62828', roughness: 0.4 });
    const body = new THREE.Mesh(new THREE.BoxGeometry(0.24 * S, 0.12 * S, 0.15 * S), red);
    body.position.y = -0.1 * S;
    const inside = new THREE.Mesh(new THREE.BoxGeometry(0.22 * S, 0.01 * S, 0.13 * S), new THREE.MeshStandardMaterial({ color: '#5a0f0f', roughness: 0.8 }));
    inside.position.y = -0.04 * S;
    const handle = new THREE.Mesh(new THREE.TorusGeometry(0.045 * S, 0.006 * S, 6, 16, Math.PI), red);
    handle.position.y = -0.045 * S;
    handle.rotation.y = Math.PI / 2;
    g.add(body, inside, handle);
  } else {
    const leather = new THREE.MeshStandardMaterial({ color: ['#5b3a29', '#2a2a2a', '#7a5c3e', '#3f4a5a'][Math.floor(S * 100) % 4], roughness: 0.55 });
    const geo = new THREE.BoxGeometry(0.17 * S, 0.14 * S, 0.06 * S, 2, 2, 2);
    const p = geo.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < p.count; i++) {
      // rounded, slightly bulging
      const y = p.getY(i) / (0.07 * S);
      p.setZ(i, p.getZ(i) * (1 - 0.35 * y * y));
    }
    geo.computeVertexNormals();
    g.add(new THREE.Mesh(geo, leather));
  }
  return shadowed(g);
}

function makeItem(garment: boolean, rgb: [number, number, number], S: number) {
  const col = new THREE.Color().setRGB(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255, THREE.SRGBColorSpace);
  if (garment) {
    // a garment held up by both hands: a cloth panel 1 unit wide (scaled to the hands' gap), hanging down
    const geo = new THREE.PlaneGeometry(1, 0.32 * S, 6, 6);
    const p = geo.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < p.count; i++) p.setZ(i, 0.015 * S * Math.sin(p.getX(i) * 9) + 0.02 * S * (0.16 * S - p.getY(i)) / (0.32 * S));
    geo.computeVertexNormals();
    const g = new THREE.Group();
    g.add(new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: col, roughness: 0.9, side: THREE.DoubleSide })));
    return shadowed(g);
  }
  const g = new THREE.Group();
  const m = new THREE.Mesh(new THREE.BoxGeometry(0.075 * S, 0.1 * S, 0.04 * S), new THREE.MeshStandardMaterial({ color: col, roughness: 0.4 }));
  const label = new THREE.Mesh(new THREE.BoxGeometry(0.077 * S, 0.035 * S, 0.042 * S), new THREE.MeshStandardMaterial({ color: '#f4f1ea', roughness: 0.5 }));
  g.add(m, label);
  return shadowed(g);
}

// ------------------------------------------------------------------ the engine
class Engine {
  renderer: THREE.WebGLRenderer;
  env: THREE.Texture;
  views = new Set<View>();
  raf = 0;
  grain: HTMLCanvasElement;
  private v = new THREE.Vector3();

  constructor() {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance', preserveDrawingBuffer: false });
    this.renderer.setPixelRatio(1);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.95;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.setSize(640, 360, false);
    this.env = environment(this.renderer);
    this.grain = document.createElement('canvas');
    this.grain.width = this.grain.height = 128;
    const g = this.grain.getContext('2d')!;
    const img = g.createImageData(128, 128);
    for (let i = 0; i < img.data.length; i += 4) {
      const v = 128 + (Math.random() - 0.5) * 255;
      img.data[i] = img.data[i + 1] = img.data[i + 2] = v;
      img.data[i + 3] = 255;
    }
    g.putImageData(img, 0, 0);
  }

  add(v: View) {
    v.people = new Map();
    v.frames = 0;
    v.fpsT = performance.now();
    this.views.add(v);
    if (!this.raf) this.raf = requestAnimationFrame(this.loop);
  }

  remove(v: View) {
    this.views.delete(v);
    v.people?.forEach((p) => p.dispose());
    v.set?.dispose();
    if (!this.views.size && this.raf) {
      cancelAnimationFrame(this.raf);
      this.raf = 0;
    }
  }

  private loop = (ts: number) => {
    this.raf = requestAnimationFrame(this.loop);
    if (document.visibilityState !== 'visible') return;
    for (const v of this.views) {
      if (!v.visible || !v.feed.kind) continue;
      const minGap = v.compact ? 1000 / 30 - 2 : 0;
      if (v.last && ts - v.last < minGap) continue;
      v.last = ts;
      try {
        this.draw(v);
      } catch (e) {
        console.error('3D camera view', e);
      }
      v.frames! += 1;
      if (ts - v.fpsT! > 1000) {
        v.fps = (v.frames! * 1000) / (ts - v.fpsT!);
        v.frames = 0;
        v.fpsT = ts;
      }
    }
  };

  /** Draw one view at the feed's current time. Exposed for tests (stepped clock, no RAF). */
  draw(v: View) {
    const kind = v.feed.kind!;
    if (!v.set || v.setKind !== kind) {
      v.set?.dispose();
      v.set = buildSet(kind);
      v.set.scene.environment = this.env;
      v.set.scene.environmentIntensity = 0.35;
      v.setKind = kind;
    }
    const set = v.set;
    const t = v.feed.now();
    set.tick(t);

    // shoppers in view now
    const seen = new Set<string>();
    for (const a of v.feed.actors()) {
      if (!a.frames || t < a.t0 || t > a.t1) continue;
      let p = v.people!.get(a.key);
      if (!p) {
        p = new Shopper(a, set.scene);
        v.people!.set(a.key, p);
      }
      if (p.update(t, set.ref, set.actZ)) seen.add(a.key);
    }
    for (const [key, p] of v.people!)
      if (!seen.has(key)) {
        p.dispose();
        v.people!.delete(key);
      }

    // render into the shared GL canvas, then copy into the view's canvas
    const cw = v.canvas.clientWidth || 640;
    const ch = v.canvas.clientHeight || 360;
    const dpr = Math.min(window.devicePixelRatio || 1, v.compact ? 1.5 : 2);
    // the picture is always 16:9 (object-fit: cover crops it to the tile, like the camera image)
    let w = Math.round(Math.max(cw, (ch * 16) / 9) * dpr);
    w = Math.min(w, v.compact ? 960 : 1600);
    const h = Math.round((w * 9) / 16);
    const gl = this.renderer.domElement;
    if (gl.width < w || gl.height < h) this.renderer.setSize(Math.max(gl.width, w), Math.max(gl.height, h), false);
    this.renderer.setViewport(0, 0, w, h);
    this.renderer.setScissor(0, 0, w, h);
    this.renderer.setScissorTest(true);
    const cam = set.angles[v.angle ?? 'front'] ?? set.camera;
    this.renderer.render(set.scene, cam);
    if (v.canvas.width !== w || v.canvas.height !== h) {
      v.canvas.width = w;
      v.canvas.height = h;
    }
    const ctx = v.canvas.getContext('2d')!;
    ctx.drawImage(gl, 0, gl.height - h, w, h, 0, 0, w, h);
    this.post(v, ctx, w, h, t);
  }

  private project(p: THREE.Vector3, cam: THREE.Camera, w: number, h: number): [number, number] {
    this.v.copy(p).project(cam);
    return [((this.v.x + 1) / 2) * w, ((1 - this.v.y) / 2) * h];
  }

  private post(v: View, ctx: CanvasRenderingContext2D, w: number, h: number, t: number) {
    const cam = v.set!.angles[v.angle ?? 'front'] ?? v.set!.camera;
    const k = w / 640;
    const people = [...v.people!.values()];
    // heads: pixelated, as the edge box blurs them before anything leaves the store
    ctx.imageSmoothingEnabled = false;
    for (const p of people) {
      const [x, y] = this.project(p.person.headCenter, cam, w, h);
      const top = this.project(p.person.headCenter.clone().add(new THREE.Vector3(0, p.person.headRadius, 0)), cam, w, h);
      const r = Math.max(6, Math.abs(y - top[1]) * 1.15);
      const cell = Math.max(3, r / 3.2);
      const sw = Math.max(1, Math.round((2 * r) / cell));
      const tmp = tmpCanvas(sw, sw);
      tmp.getContext('2d')!.drawImage(v.canvas, x - r, y - r, 2 * r, 2 * r, 0, 0, sw, sw);
      ctx.save();
      ctx.beginPath();
      ctx.ellipse(x, y, r * 0.85, r, 0, 0, Math.PI * 2);
      ctx.clip();
      ctx.drawImage(tmp, 0, 0, sw, sw, x - r, y - r, 2 * r, 2 * r);
      ctx.restore();
    }
    ctx.imageSmoothingEnabled = true;

    // sensor grain + lens vignette
    ctx.save();
    ctx.globalAlpha = 0.09;
    ctx.globalCompositeOperation = 'soft-light';
    const pat = ctx.createPattern(this.grain, 'repeat')!;
    pat.setTransform(new DOMMatrix().translate(Math.random() * 128, Math.random() * 128));
    ctx.fillStyle = pat;
    ctx.fillRect(0, 0, w, h);
    ctx.restore();
    const vg = ctx.createRadialGradient(w / 2, h / 2, h * 0.45, w / 2, h / 2, w * 0.62);
    vg.addColorStop(0, 'rgba(0,0,0,0)');
    vg.addColorStop(1, 'rgba(0,0,0,0.38)');
    ctx.fillStyle = vg;
    ctx.fillRect(0, 0, w, h);

    // overlay from the 3D bodies
    const L = v.layers();
    const tags = v.feed.tags();
    const s = k * (v.compact ? 1.5 : 1.15);
    const fs = (v.compact ? 13 : 10) * s;
    ctx.lineCap = 'round';
    ctx.font = `${fs}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    for (const p of people) {
      const pts = p.J.map((j) => this.project(j, cam, w, h));
      const tag = tags.get(p.a.id);
      const c = tag?.watch ? COLOR.watch : COLOR.person;
      if (L.body) {
        ctx.strokeStyle = 'rgba(255,255,255,0.9)';
        ctx.lineWidth = 2 * s;
        ctx.beginPath();
        for (const [a, b] of BONES) {
          ctx.moveTo(...pts[a]);
          ctx.lineTo(...pts[b]);
        }
        ctx.stroke();
        ctx.fillStyle = c;
        for (let i = 5; i < 17; i++) {
          ctx.beginPath();
          ctx.arc(pts[i][0], pts[i][1], 2.4 * s, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      if (L.boxes) {
        const head = this.project(p.person.headCenter.clone().add(new THREE.Vector3(0, p.person.headRadius, 0)), cam, w, h);
        const xs = pts.map((q) => q[0]);
        const ys = [...pts.map((q) => q[1]), head[1]];
        const m = 6 * k;
        const x1 = Math.min(...xs) - m;
        const y1 = Math.min(...ys) - m;
        const x2 = Math.max(...xs) + m;
        const y2 = Math.max(...ys) + m * 1.6;
        ctx.strokeStyle = c;
        ctx.lineWidth = (tag?.watch ? 2.4 : 1.4) * s;
        roundRect(ctx, x1, y1, x2 - x1, y2 - y1, 3 * s);
        ctx.stroke();
        if (L.labels) label(ctx, `#${p.a.id}${tag?.visitor ? ` · ${tag.visitor}` : ''}${tag?.note ? ` · ${tag.note}` : tag?.watch ? ' · watch' : ''}`, x1 + 2 * s, Math.max(fs, y1 - 3 * s), c, s);
      }
      if (L.boxes) {
        const objs: [THREE.Object3D, string, string][] = [];
        if (p.bag) objs.push([p.bag, 'bag', COLOR.bag]);
        p.items.forEach((o) => objs.push([o, 'product', COLOR.product]));
        for (const [o, name, col] of objs) {
          const b = new THREE.Box3().setFromObject(o);
          const corners = [0, 1, 2, 3, 4, 5, 6, 7].map((i) =>
            this.project(new THREE.Vector3(i & 1 ? b.max.x : b.min.x, i & 2 ? b.max.y : b.min.y, i & 4 ? b.max.z : b.min.z), cam, w, h),
          );
          const ox1 = Math.min(...corners.map((q) => q[0])) - 2 * k;
          const oy1 = Math.min(...corners.map((q) => q[1])) - 2 * k;
          const ox2 = Math.max(...corners.map((q) => q[0])) + 2 * k;
          const oy2 = Math.max(...corners.map((q) => q[1])) + 2 * k;
          ctx.fillStyle = col + '2e';
          ctx.fillRect(ox1, oy1, ox2 - ox1, oy2 - oy1);
          ctx.strokeStyle = col;
          ctx.lineWidth = 1.8 * s;
          roundRect(ctx, ox1, oy1, ox2 - ox1, oy2 - oy1, 2 * s);
          ctx.stroke();
          if (L.labels) label(ctx, `${name} → #${p.a.id}`, ox1, oy2 + fs, col, s * 0.9);
        }
      }
    }

    // recorder bar: camera, store time, REC
    const bh = Math.round(18 * k);
    ctx.fillStyle = 'rgba(12,12,12,0.62)';
    ctx.fillRect(0, 0, w, bh);
    ctx.font = `${Math.round(11 * k)}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    ctx.fillStyle = '#e6e6e6';
    ctx.textBaseline = 'middle';
    ctx.fillText(`${v.code}  ${dvrTime(t)}`, 6 * k, bh / 2 + 0.5);
    const right = v.badge ?? 'SIMULATED 3D';
    const tw = ctx.measureText(right).width;
    ctx.fillStyle = '#7fd0ff';
    ctx.fillText(right, w - tw - 8 * k, bh / 2 + 0.5);
    if (!v.badge && Math.floor(t * 1.2) % 2 === 0) {
      ctx.fillStyle = '#ff3b30';
      ctx.beginPath();
      ctx.arc(w - tw - 18 * k, bh / 2, 3.6 * k, 0, Math.PI * 2);
      ctx.fill();
    }
    if (v.showFps && v.fps) {
      ctx.fillStyle = 'rgba(255,255,255,0.75)';
      ctx.fillText(`${Math.round(v.fps)} fps`, 6 * k, h - 9 * k);
    }
    ctx.textBaseline = 'alphabetic';
  }
}

const TZ_FMT = new Intl.DateTimeFormat('en-GB', {
  timeZone: 'Asia/Kolkata', day: '2-digit', month: '2-digit', year: 'numeric', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false,
});
function dvrTime(t: number) {
  const p = Object.fromEntries(TZ_FMT.formatToParts(new Date(t * 1000)).map((x) => [x.type, x.value]));
  return `${p.day}-${p.month}-${p.year} ${p.hour}:${p.minute}:${p.second}`;
}

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, r);
}

function label(ctx: CanvasRenderingContext2D, text: string, x: number, y: number, c: string, s: number) {
  ctx.lineWidth = 2.5 * s;
  ctx.strokeStyle = '#000';
  ctx.strokeText(text, x, y);
  ctx.fillStyle = c;
  ctx.fillText(text, x, y);
}

let tmp: HTMLCanvasElement | null = null;
function tmpCanvas(w: number, h: number) {
  tmp ??= document.createElement('canvas');
  if (tmp.width !== w || tmp.height !== h) {
    tmp.width = w;
    tmp.height = h;
  }
  return tmp;
}

let engine: Engine | null | undefined;
/** The page's 3D engine, or null when this browser has no WebGL (then the views fall back to JPEG frames). */
export function getEngine(): Engine | null {
  if (engine !== undefined) return engine;
  try {
    const probe = document.createElement('canvas');
    if (!(probe.getContext('webgl2') || probe.getContext('webgl'))) throw new Error('no WebGL');
    engine = new Engine();
  } catch (e) {
    console.warn('3D camera views unavailable:', e);
    engine = null;
  }
  return engine;
}

export { IMG_H, IMG_W };
export type { Engine };
