/**
 * The five store sections as lit 3D sets (entrance, grocery, apparel, electronics, billing), each seen by a
 * ceiling CCTV camera. The simulator works in a 640 x 360 picture; `floorAt` turns a point of that picture
 * into the spot on the shop floor under it, so shoppers stand where the camera pipeline sees them.
 */
import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';

import { Person, lookFor } from './person';
import { floorRough, floorTiles, labelAtlas, priceStrip, rng, screen, sign, street } from './textures';

export const IMG_W = 640;
export const IMG_H = 360;
const CAM_HEIGHT = 2.9;
const CAM_PITCH = THREE.MathUtils.degToRad(21);
const FOV = 52;

import type { Angle } from './world-angles';

export type { Angle } from './world-angles';

export interface StoreSet {
  scene: THREE.Scene;
  /** What the view is drawn with (the wall camera). */
  camera: THREE.PerspectiveCamera;
  /** The same place from other mounting points. */
  angles: Record<Angle, THREE.PerspectiveCamera>;
  /** The simulator's camera (picture -> floor). */
  ref: THREE.PerspectiveCamera;
  /** Where shoppers stand while they act (reach a shelf, scan a pass, pay): z of the spot, and the fixture. */
  actZ: number;
  /** Animated bits (cashiers, screens). */
  tick(t: number): void;
  dispose(): void;
}

/**
 * The simulator's camera: maps its 640 x 360 picture onto the floor. The camera the view is drawn with sits
 * a little further back and wider (`viewCamera`), so shoppers near the bottom of the simulator's picture are
 * seen head to toe.
 */
export function makeCamera() {
  const cam = new THREE.PerspectiveCamera(FOV, IMG_W / IMG_H, 0.1, 60);
  cam.position.set(0, CAM_HEIGHT, 0);
  cam.rotation.set(-CAM_PITCH, 0, 0, 'YXZ');
  cam.updateMatrixWorld(true);
  cam.updateProjectionMatrix();
  return cam;
}

export function viewCamera() {
  const cam = new THREE.PerspectiveCamera(53, IMG_W / IMG_H, 0.1, 60);
  cam.position.set(0, CAM_HEIGHT + 0.15, 0.9);
  cam.rotation.set(-CAM_PITCH - THREE.MathUtils.degToRad(2), 0, 0, 'YXZ');
  cam.updateMatrixWorld(true);
  cam.updateProjectionMatrix();
  return cam;
}

const ray = new THREE.Raycaster();
const ground = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
/** The floor point seen at pixel (x, y) of the simulator's 640 x 360 picture. */
export function floorAt(cam: THREE.Camera, x: number, y: number, out = new THREE.Vector3()) {
  ray.setFromCamera(new THREE.Vector2((x / IMG_W) * 2 - 1, 1 - (y / IMG_H) * 2), cam);
  if (!ray.ray.intersectPlane(ground, out)) out.set(0, 0, -4);
  return out;
}

// ------------------------------------------------------------------ building blocks
type Mats = Record<string, THREE.Material>;

function mats(): Mats {
  const strip = priceStrip();
  return {
    metal: new THREE.MeshStandardMaterial({ color: '#c9ccd1', roughness: 0.38, metalness: 0.75 }),
    darkMetal: new THREE.MeshStandardMaterial({ color: '#3a3f46', roughness: 0.45, metalness: 0.6 }),
    shelfBack: new THREE.MeshStandardMaterial({ color: '#b9b4aa', roughness: 0.8 }),
    wood: new THREE.MeshStandardMaterial({ color: '#8a6a4b', roughness: 0.6 }),
    laminate: new THREE.MeshStandardMaterial({ color: '#efe9de', roughness: 0.4 }),
    steel: new THREE.MeshStandardMaterial({ color: '#b8bcc2', roughness: 0.25, metalness: 0.9 }),
    black: new THREE.MeshStandardMaterial({ color: '#16181b', roughness: 0.35, metalness: 0.2 }),
    glass: new THREE.MeshPhysicalMaterial({ color: '#dfeef2', roughness: 0.05, transmission: 0.0, transparent: true, opacity: 0.22, metalness: 0.1 }),
    strip: new THREE.MeshStandardMaterial({ map: strip, roughness: 0.5 }),
    wall: new THREE.MeshStandardMaterial({ color: '#e2d6c2', roughness: 0.92 }),
    ceiling: new THREE.MeshStandardMaterial({ color: '#f4f1ea', roughness: 0.95 }),
    lightPanel: new THREE.MeshStandardMaterial({ color: '#ffffff', emissive: '#fffaf0', emissiveIntensity: 2.2 }),
    label: new THREE.MeshStandardMaterial({ map: labelAtlas(), roughness: 0.45 }),
    plastic: new THREE.MeshStandardMaterial({ roughness: 0.3 }),
    cloth: new THREE.MeshStandardMaterial({ roughness: 0.92 }),
  };
}

function shadowed<T extends THREE.Object3D>(o: T) {
  o.castShadow = o.receiveShadow = true;
  return o;
}

function box(w: number, h: number, d: number, m: THREE.Material, x: number, y: number, z: number, parent: THREE.Object3D) {
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), m);
  mesh.position.set(x, y, z);
  mesh.castShadow = mesh.receiveShadow = true;
  parent.add(mesh);
  return mesh;
}

/** A box geometry whose front and sides show one cell of the 4 x 4 label atlas. */
function labelBox(cell: number) {
  const g = new THREE.BoxGeometry(1, 1, 1);
  const uv = g.attributes.uv as THREE.BufferAttribute;
  const cx = (cell % 4) / 4;
  const cy = 1 - (Math.floor(cell / 4) + 1) / 4;
  for (let i = 0; i < uv.count; i++) uv.setXY(i, cx + uv.getX(i) / 4, cy + uv.getY(i) / 4);
  return g;
}

function labelCylinder(cell: number) {
  const g = new THREE.CylinderGeometry(0.5, 0.5, 1, 14);
  const uv = g.attributes.uv as THREE.BufferAttribute;
  const cx = (cell % 4) / 4;
  const cy = 1 - (Math.floor(cell / 4) + 1) / 4;
  for (let i = 0; i < uv.count; i++) uv.setXY(i, cx + (uv.getX(i) % 1) / 4, cy + uv.getY(i) / 4);
  return g;
}

/** Collects many small items and turns them into a few instanced meshes (one draw call per shape). */
class Instancer {
  /** Applied to everything added (items of a fixture placed in a rotated / moved group). */
  xf = new THREE.Matrix4();
  private items = new Map<string, { geo: THREE.BufferGeometry; mat: THREE.Material; list: { m: THREE.Matrix4; c: THREE.Color }[] }>();
  add(key: string, geo: () => THREE.BufferGeometry, mat: THREE.Material, pos: THREE.Vector3, scale: THREE.Vector3, color: THREE.Color, rotY = 0) {
    let e = this.items.get(key);
    if (!e) {
      e = { geo: geo(), mat, list: [] };
      this.items.set(key, e);
    }
    const m = new THREE.Matrix4().compose(pos, new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), rotY), scale).premultiply(this.xf);
    e.list.push({ m, c: color });
  }
  build(parent: THREE.Object3D, shadows = true) {
    for (const { geo, mat, list } of this.items.values()) {
      const im = new THREE.InstancedMesh(geo, mat, list.length);
      list.forEach(({ m, c }, i) => {
        im.setMatrixAt(i, m);
        im.setColorAt(i, c);
      });
      im.castShadow = shadows;
      im.receiveShadow = true;
      parent.add(im);
    }
  }
}

const PRODUCT_TINTS = ['#ffffff', '#fff3e0', '#e3f2fd', '#fce4ec', '#f1f8e9', '#fffde7', '#ede7f6'];

/** A gondola shelf unit (2 m high) filled with packets, boxes, bottles and jars. */
function gondola(root: THREE.Object3D, inst: Instancer, M: Mats, x: number, z: number, width: number, seed: number, style: 'grocery' | 'electronics') {
  const r = rng(seed);
  const H = 2.05;
  const D = 0.5;
  box(width, H, 0.04, M.shelfBack, x, H / 2, z - D / 2, root);
  box(0.04, H, D, M.metal, x - width / 2, H / 2, z, root);
  box(0.04, H, D, M.metal, x + width / 2, H / 2, z, root);
  box(width, 0.12, D, M.darkMetal, x, 0.06, z, root);
  const levels = style === 'grocery' ? [0.14, 0.52, 0.88, 1.24, 1.6] : [0.14, 0.6, 1.06, 1.52];
  levels.forEach((y0, li) => {
    box(width, 0.025, D, M.metal, x, y0, z, root);
    const strip = box(width, 0.035, 0.005, M.strip, x, y0 - 0.005, z + D / 2 + 0.003, root);
    strip.castShadow = false;
    const gap = (levels[li + 1] ?? H) - y0 - 0.06;
    let cx = x - width / 2 + 0.04;
    while (cx < x + width / 2 - 0.08) {
      const kind = r();
      const tint = new THREE.Color(PRODUCT_TINTS[Math.floor(r() * PRODUCT_TINTS.length)]);
      const cell = Math.floor(r() * 16);
      if (style === 'grocery' && li === 0) {
        // sacks of atta / rice on the bottom shelf
        const w = 0.28 + r() * 0.08;
        const h = Math.min(gap, 0.3);
        inst.add(`sack${cell % 4}`, () => labelBox(cell % 4), M.label, new THREE.Vector3(cx + w / 2, y0 + 0.012 + h / 2, z + 0.02), new THREE.Vector3(w, h, 0.36), tint, (r() - 0.5) * 0.12);
        cx += w + 0.02;
      } else if (style === 'grocery' && kind < 0.32) {
        // bottles: a run of the same product
        const n = 3 + Math.floor(r() * 4);
        const rad = 0.035 + r() * 0.02;
        const h = Math.min(gap * 0.95, 0.18 + r() * 0.12);
        const col = new THREE.Color().setHSL(r(), 0.5, 0.45);
        for (let i = 0; i < n && cx < x + width / 2 - 0.06; i++) {
          for (const dz of [0.1, -0.06]) inst.add(`bottle${cell}`, () => labelCylinder(cell), M.label, new THREE.Vector3(cx + rad, y0 + 0.012 + h / 2, z + dz), new THREE.Vector3(rad * 2, h, rad * 2), tint, r() * 6);
          inst.add('cap', () => new THREE.CylinderGeometry(0.5, 0.5, 1, 10), M.plastic, new THREE.Vector3(cx + rad, y0 + 0.012 + h + 0.012, z + 0.1), new THREE.Vector3(rad * 1.1, 0.025, rad * 1.1), col);
          cx += rad * 2 + 0.008;
        }
      } else {
        const n = 2 + Math.floor(r() * 5);
        const w = style === 'electronics' ? 0.12 + r() * 0.12 : 0.06 + r() * 0.1;
        const h = Math.min(gap * 0.92, style === 'electronics' ? 0.16 + r() * 0.2 : 0.12 + r() * 0.2);
        const d = 0.1 + r() * 0.1;
        const t = style === 'electronics' ? new THREE.Color().setHSL(0.58 + r() * 0.1, 0.2, 0.2 + r() * 0.4) : tint;
        for (let i = 0; i < n && cx < x + width / 2 - 0.06; i++) {
          for (const dz of [D / 2 - d / 2 - 0.02, D / 2 - d * 1.5 - 0.03])
            inst.add(`box${cell}`, () => labelBox(cell), M.label, new THREE.Vector3(cx + w / 2, y0 + 0.012 + h / 2, z + dz), new THREE.Vector3(w, h, d), t, (r() - 0.5) * 0.06);
          cx += w + 0.006;
        }
        cx += 0.01;
      }
    }
  });
  // header sign strip
  box(width, 0.22, 0.04, M.darkMetal, x, H + 0.11, z + D / 2 - 0.02, root);
}

function clothesRack(root: THREE.Object3D, inst: Instancer, M: Mats, x: number, z: number, len: number, seed: number) {
  const r = rng(seed);
  const H = 1.45;
  for (const s of [-1, 1]) {
    const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.015, 0.015, H, 8), M.steel);
    leg.position.set(x + (s * len) / 2, H / 2, z);
    leg.castShadow = true;
    root.add(leg);
    box(0.04, 0.02, 0.5, M.steel, x + (s * len) / 2, 0.01, z, root);
  }
  const rail = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.012, len, 8), M.steel);
  rail.rotation.z = Math.PI / 2;
  rail.position.set(x, H, z);
  root.add(rail);
  const base = new THREE.Color().setHSL(r(), 0.45, 0.45);
  for (let cx = x - len / 2 + 0.05; cx < x + len / 2 - 0.04; cx += 0.045 + r() * 0.02) {
    const c = r() < 0.6 ? base.clone().offsetHSL((r() - 0.5) * 0.1, 0, (r() - 0.5) * 0.2) : new THREE.Color().setHSL(r(), 0.4, 0.3 + r() * 0.4);
    const h = 0.62 + r() * 0.25;
    inst.add('garment', () => {
      const g = new THREE.BoxGeometry(1, 1, 1, 1, 4, 1);
      // shoulders narrower than the hem
      const p = g.attributes.position as THREE.BufferAttribute;
      for (let i = 0; i < p.count; i++) if (p.getY(i) > 0.3) p.setZ(i, p.getZ(i) * 0.75);
      g.computeVertexNormals();
      return g;
    }, M.cloth, new THREE.Vector3(cx, H - 0.04 - h / 2, z), new THREE.Vector3(0.025, h, 0.46), c, (r() - 0.5) * 0.15);
  }
}

function foldedTable(root: THREE.Object3D, inst: Instancer, M: Mats, x: number, z: number, seed: number) {
  const r = rng(seed);
  box(1.4, 0.76, 0.7, M.wood, x, 0.38, z, root);
  for (let i = 0; i < 5; i++)
    for (let j = 0; j < 2; j++) {
      const c = new THREE.Color().setHSL(r(), 0.35, 0.3 + r() * 0.45);
      const n = 3 + Math.floor(r() * 4);
      for (let k = 0; k < n; k++)
        inst.add('fold', () => new THREE.BoxGeometry(1, 1, 1), M.cloth, new THREE.Vector3(x - 0.56 + i * 0.28, 0.78 + k * 0.045, z - 0.16 + j * 0.32), new THREE.Vector3(0.25, 0.04, 0.28), c.clone().offsetHSL(0, 0, (r() - 0.5) * 0.06), (r() - 0.5) * 0.1);
    }
}

function signPanel(root: THREE.Object3D, text: string, sub: string, x: number, y: number, z: number, w = 2.6) {
  const m = new THREE.MeshStandardMaterial({ map: sign(text, sub), roughness: 0.6, emissive: '#ffffff', emissiveMap: sign(text, sub), emissiveIntensity: 0.25 });
  const p = new THREE.Mesh(new THREE.PlaneGeometry(w, w / 4), m);
  p.position.set(x, y, z);
  root.add(p);
}

function roomShell(root: THREE.Object3D, M: Mats, backZ: number, backWall = true) {
  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(40, 40),
    new THREE.MeshStandardMaterial({ map: floorTiles('#c9c1b1', '#8f8778'), roughnessMap: floorRough(), roughness: 0.5, metalness: 0.0 }),
  );
  const ft = (floor.material as THREE.MeshStandardMaterial).map!;
  ft.repeat.set(40 / 2.4, 40 / 2.4);
  floorRough().repeat.set(40 / 2.4, 40 / 2.4);
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  root.add(floor);
  if (backWall) {
    const back = new THREE.Mesh(new THREE.PlaneGeometry(40, 6), M.wall);
    back.position.set(0, 3, backZ);
    back.receiveShadow = true;
    root.add(back);
  }
  // skirting
  box(40, 0.12, 0.02, M.darkMetal, 0, 0.06, backZ + 0.01, root);
  for (const sx of [-8.2, 8.2]) {
    const side = new THREE.Mesh(new THREE.PlaneGeometry(14, 3.4), M.wall);
    side.rotation.y = -Math.sign(sx) * Math.PI / 2;
    side.position.set(sx, 1.7, backZ + 7);
    side.receiveShadow = true;
    root.add(side);
  }
  const ceil = new THREE.Mesh(new THREE.PlaneGeometry(40, 40), M.ceiling);
  ceil.rotation.x = Math.PI / 2;
  ceil.position.y = 3.4;
  root.add(ceil);
  for (let x = -6; x <= 6; x += 3) for (let z = backZ + 1; z < 2; z += 2.5) {
    const p = new THREE.Mesh(new THREE.PlaneGeometry(1.2, 0.3), M.lightPanel);
    p.rotation.x = Math.PI / 2;
    p.position.set(x, 3.39, z);
    root.add(p);
  }
}

// ------------------------------------------------------------------ the sets
export function buildSet(kind: string, store = 'Anand Super Mart'): StoreSet {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#bdb6a8');
  scene.fog = new THREE.Fog('#bdb6a8', 10, 24);
  const ref = makeCamera();
  const camera = viewCamera();
  const M = mats();
  const inst = new Instancer();
  const root = new THREE.Group();
  scene.add(root);
  const ticks: ((t: number) => void)[] = [];
  const extra: { dispose(): void }[] = [];

  // lights: warm ceiling fluorescents (soft sky light + one shadow-casting key) and a fill from the door side
  scene.add(new THREE.HemisphereLight('#fff3e0', '#5e5448', 0.75));
  const key = new THREE.DirectionalLight('#fff1dc', 2.6);
  key.position.set(2.6, 6.5, 1.5);
  key.target.position.set(0, 0, -4);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  const sc = key.shadow.camera as THREE.OrthographicCamera;
  sc.left = -6;
  sc.right = 6;
  sc.top = 5;
  sc.bottom = -5;
  sc.near = 1;
  sc.far = 16;
  key.shadow.bias = -0.0004;
  key.shadow.normalBias = 0.03;
  key.shadow.radius = 5;
  scene.add(key, key.target);
  const fill = new THREE.PointLight('#e8f0ff', 6, 12, 1.6);
  fill.position.set(-3, 2.8, -1.5);
  scene.add(fill);

  const at = (x: number, y: number) => floorAt(ref, x, y);
  let actZ = at(320, 240 + 0.5 * 178).z - 0.55;
  const shelfZ = actZ - 0.5;      // front of the fixtures the shoppers face
  const backZ = shelfZ - 1.6;
  roomShell(root, M, backZ, kind !== 'entry');

  if (kind === 'grocery' || kind === 'electronics') {
    const style = kind;
    const w = 1.33;
    for (let i = -4; i <= 4; i++) gondola(root, inst, M, i * (w + 0.02), shelfZ - 0.25, w, 100 + i * 7 + (kind === 'grocery' ? 0 : 50), style);
    // side aisles running back into the store
    for (const s of [-1, 1])
      for (let j = 0; j < 3; j++) {
        const g = new THREE.Group();
        g.rotation.y = (-s * Math.PI) / 2;
        g.position.set(s * 6.4, 0, backZ + 0.6 + j * 1.22);
        g.updateMatrix();
        inst.xf.copy(g.matrix);
        gondola(g, inst, M, 0, 0, 1.2, 300 + j * 11 + s * 5, style);
        inst.xf.identity();
        root.add(g);
      }
    signPanel(root, kind === 'grocery' ? 'GROCERY' : 'ELECTRONICS', kind === 'grocery' ? 'staples · snacks · dairy' : 'audio · cables · power', -1.6, 2.75, backZ + 0.05);
    signPanel(root, store.toUpperCase(), 'open 8 am – 10 pm', 2.2, 2.75, backZ + 0.05);
    if (kind === 'electronics') {
      // TVs on the wall above the shelves
      for (let i = 0; i < 4; i++) {
        const tv = new THREE.Group();
        box(1.0, 0.6, 0.05, M.black, 0, 0, 0, tv);
        const scr = new THREE.Mesh(new THREE.PlaneGeometry(0.94, 0.54), new THREE.MeshBasicMaterial({ map: screen('tv', i + 1) }));
        scr.position.z = 0.027;
        tv.add(scr);
        tv.position.set(-4.2 + i * 2.8 + (i > 1 ? 0.6 : 0), 2.55, backZ + 0.08);
        if (i === 1 || i === 2) tv.position.x = i === 1 ? 4.6 : -4.9;
        root.add(tv);
      }
    }
  } else if (kind === 'dairy') {
    // chilled cabinets with glass doors along the back, snack shelves at the sides
    const fridgeMat = new THREE.MeshStandardMaterial({ color: '#e9edf0', roughness: 0.35, metalness: 0.3 });
    const glow = new THREE.MeshStandardMaterial({ color: '#f4fbff', emissive: '#eaf6ff', emissiveIntensity: 0.9 });
    for (let i = -3; i <= 3; i++) {
      const x = i * 1.5;
      const z = shelfZ - 0.35;
      // open-front cabinet: back, sides, top and plinth (glass doors in front)
      box(1.46, 2.1, 0.04, fridgeMat, x, 1.05, z - 0.36, root);
      for (const sx of [-0.71, 0.71]) box(0.04, 2.1, 0.75, fridgeMat, x + sx, 1.05, z, root);
      box(1.46, 0.12, 0.75, fridgeMat, x, 2.04, z, root);
      box(1.46, 0.2, 0.75, M.darkMetal, x, 0.1, z, root);
      const inner = box(1.3, 1.75, 0.02, glow, x, 1.08, z - 0.33, root);
      inner.castShadow = false;
      const r = rng(500 + i);
      for (const y of [0.35, 0.75, 1.15, 1.55]) {
        box(1.3, 0.02, 0.6, M.steel, x, y, z, root);
        for (let cx = x - 0.6; cx < x + 0.58; cx += 0.085) {
          const milk = r() < 0.5;
          const col = milk ? new THREE.Color().setHSL(0.58 + r() * 0.08, 0.5, 0.55) : new THREE.Color().setHSL(r() * 0.15, 0.7, 0.55);
          const hgt = milk ? 0.24 : 0.12 + r() * 0.08;
          inst.add(milk ? 'milk' : `tub${Math.floor(r() * 4)}`, milk ? () => labelBox(3) : () => labelCylinder(5), M.label, new THREE.Vector3(cx, y + 0.01 + hgt / 2, z + 0.12), new THREE.Vector3(0.075, hgt, milk ? 0.075 : 0.075), col, 0);
        }
      }
      for (const dx of [-0.36, 0.36]) {
        const door = new THREE.Mesh(new THREE.PlaneGeometry(0.7, 1.85), M.glass);
        door.position.set(x + dx, 1.08, z + 0.38);
        root.add(door);
        box(0.025, 0.5, 0.03, M.steel, x + dx + (dx < 0 ? 0.3 : -0.3), 1.15, z + 0.41, root);
      }
      box(1.46, 0.2, 0.06, new THREE.MeshStandardMaterial({ color: '#1f5fa8', emissive: '#1f5fa8', emissiveIntensity: 0.6 }), x, 2.05, z + 0.38, root);
    }
    for (const s2 of [-1, 1])
      for (let j = 0; j < 3; j++) {
        const g = new THREE.Group();
        g.rotation.y = (-s2 * Math.PI) / 2;
        g.position.set(s2 * 6.4, 0, backZ + 0.6 + j * 1.22);
        g.updateMatrix();
        inst.xf.copy(g.matrix);
        gondola(g, inst, M, 0, 0, 1.2, 320 + j * 3 + s2, 'grocery');
        inst.xf.identity();
        root.add(g);
      }
    signPanel(root, 'DAIRY & SNACKS', 'milk · curd · paneer · namkeen', -1.0, 2.85, backZ + 0.05, 3.0);
  } else if (kind === 'corridor') {
    // the mall corridor outside the shop: shop fronts, a pillar, benches and plants
    const fronts: [string, string, string, number][] = [
      [store.toUpperCase(), 'groceries · apparel · electronics', '#1d2a33', -3.4],
      ['MASALA CAFÉ', 'chai · snacks', '#5b2d1f', 1.2],
      ['SHOE STUDIO', 'footwear', '#2f3d2a', 4.9],
    ];
    for (const [name, sub, col, x] of fronts) {
      const w = name === store.toUpperCase() ? 4.2 : 3.2;
      box(w, 0.06, 0.2, M.steel, x, 2.6, backZ + 0.1, root);
      const glass = new THREE.Mesh(new THREE.PlaneGeometry(w - 0.2, 2.5), M.glass);
      glass.position.set(x, 1.3, backZ + 0.12);
      root.add(glass);
      const inside = new THREE.Mesh(new THREE.PlaneGeometry(w - 0.2, 2.5), new THREE.MeshBasicMaterial({ map: street(), color: '#f3e6cf' }));
      inside.position.set(x, 1.3, backZ + 0.03);
      root.add(inside);
      const sm = new THREE.MeshStandardMaterial({ map: sign(name, sub, col), emissive: '#ffffff', emissiveMap: sign(name, sub, col), emissiveIntensity: 0.35 });
      const p = new THREE.Mesh(new THREE.PlaneGeometry(w * 0.86, w * 0.215), sm);
      p.position.set(x, 3.0, backZ + 0.13);
      root.add(p);
    }
    for (const x of [-0.95, 3.2, 6.7]) box(0.5, 3.4, 0.5, M.wall, x, 1.7, backZ + 0.3, root);
    // benches and planters down the middle-back of the corridor
    for (const x of [-1.6, 3.2]) {
      box(1.6, 0.06, 0.45, M.wood, x, 0.45, shelfZ + 0.2, root);
      for (const dx of [-0.7, 0.7]) box(0.06, 0.45, 0.4, M.darkMetal, x + dx, 0.22, shelfZ + 0.2, root);
    }
    for (const x of [-5.4, 0.8, 5.6]) {
      const pot = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.26, 0.6, 18), new THREE.MeshStandardMaterial({ color: '#d8cbb5', roughness: 0.7 }));
      pot.position.set(x, 0.3, shelfZ + 0.2);
      const leaves = new THREE.Mesh(new THREE.IcosahedronGeometry(0.55, 2), new THREE.MeshStandardMaterial({ color: '#4f7a3a', roughness: 0.8, flatShading: true }));
      leaves.position.set(x, 1.05, shelfZ + 0.2);
      leaves.scale.set(1, 1.2, 1);
      root.add(shadowed(pot), shadowed(leaves));
    }
    // glossier, larger mall floor tiles
    const f = root.children[0] as THREE.Mesh;
    const fm = f.material as THREE.MeshStandardMaterial;
    fm.map = floorTiles('#b9b2a6', '#9d968a').clone();
    fm.map.needsUpdate = true;
    fm.map.repeat.set(40 / 4, 40 / 4);
    fm.roughness = 0.3;
    actZ = shelfZ + 1.2;
  } else if (kind === 'apparel') {
    for (let i = -2; i <= 2; i++) clothesRack(root, inst, M, i * 1.9, shelfZ - 0.1, 1.5, 40 + i * 3);
    // wall shelves of folded clothes behind the racks
    for (let i = -4; i <= 4; i++) {
      const x = i * 1.35;
      box(1.3, 2.2, 0.04, M.shelfBack, x, 1.1, backZ + 0.03, root);
      for (const y of [0.6, 1.05, 1.5, 1.95]) {
        box(1.3, 0.03, 0.4, M.wood, x, y, backZ + 0.22, root);
        const r = rng(i * 13 + y * 10);
        for (let k = 0; k < 4; k++) {
          const c = new THREE.Color().setHSL(r(), 0.35, 0.3 + r() * 0.4);
          for (let s = 0; s < 3; s++)
            inst.add('fold', () => new THREE.BoxGeometry(1, 1, 1), M.cloth, new THREE.Vector3(x - 0.45 + k * 0.3, y + 0.035 + s * 0.045, backZ + 0.22), new THREE.Vector3(0.26, 0.04, 0.3), c, (r() - 0.5) * 0.1);
        }
      }
    }
    foldedTable(root, inst, M, -4.4, shelfZ + 0.6, 77);
    foldedTable(root, inst, M, 4.6, shelfZ + 0.6, 78);
    // mannequin in the corner, posed like a shopper
    const man = new Person(
      { skin: new THREE.Color('#f2efe9'), hair: new THREE.Color('#f2efe9'), shirt: new THREE.Color('#7a2e3b'), pants: new THREE.Color('#2b3a55'), shoes: new THREE.Color('#f2efe9'), hairStyle: 'bald', top: 'shirt' },
      1.78,
      1,
    );
    extra.push(man);
    root.add(man.group);
    const mp = new THREE.Vector3(-5.2, 0, backZ + 1.2);
    const J = mannequinJoints(mp, 1.78, 0.35);
    man.update(J, 0.35);
    box(0.5, 0.06, 0.5, M.metal, mp.x, 0.03, mp.z, root);
    signPanel(root, 'APPAREL', 'women · men · kids', -1.4, 2.75, backZ + 0.05);
    signPanel(root, 'NEW SEASON', 'kurtas · denim · scarves', 2.4, 2.75, backZ + 0.05, 2.2);
  } else if (kind === 'entry') {
    // glass doors with the street outside
    const doorX = -2.2;
    const outside = new THREE.Mesh(new THREE.PlaneGeometry(6, 3), new THREE.MeshBasicMaterial({ map: street() }));
    outside.position.set(doorX, 1.4, backZ - 0.6);
    root.add(outside);
    const hole = new THREE.Group();
    // the front wall with an opening for the doors
    box(20, 3.5, 0.1, M.wall, doorX - 1.6 - 10, 1.75, backZ, hole);
    box(20, 3.5, 0.1, M.wall, doorX + 1.6 + 10, 1.75, backZ, hole);
    box(3.2, 1.0, 0.1, M.wall, doorX, 3.0, backZ, hole);
    root.add(hole);
    for (const x of [doorX - 1.6, doorX, doorX + 1.6]) box(0.07, 2.5, 0.1, M.steel, x, 1.25, backZ, root);
    box(3.27, 0.08, 0.1, M.steel, doorX, 2.5, backZ, root);
    for (const x of [doorX - 0.8, doorX + 0.8]) {
      const g = new THREE.Mesh(new THREE.PlaneGeometry(1.5, 2.42), M.glass);
      g.position.set(x, 1.24, backZ + 0.01);
      root.add(g);
    }
    // anti-theft gates either side of the doors
    for (const x of [doorX - 1.0, doorX + 1.0]) {
      const p = box(0.08, 1.5, 0.38, new THREE.MeshPhysicalMaterial({ color: '#f4f7fa', roughness: 0.15, transparent: true, opacity: 0.7 }), x, 0.75, backZ + 0.9, root);
      p.castShadow = true;
      box(0.09, 0.05, 0.39, new THREE.MeshStandardMaterial({ color: '#2d7ff9', emissive: '#2d7ff9', emissiveIntensity: 1.6 }), x, 1.48, backZ + 0.9, root);
    }
    // the pass scanner the customers use (they stop at image x = 300)
    const k = at(300, 240 + 0.5 * 178);
    const kiosk = new THREE.Group();
    box(0.36, 1.05, 0.28, M.darkMetal, 0, 0.525, 0, kiosk);
    const head = box(0.42, 0.3, 0.1, M.black, 0, 1.2, 0.02, kiosk);
    head.rotation.x = -0.5;
    const scr = new THREE.Mesh(new THREE.PlaneGeometry(0.36, 0.22), new THREE.MeshBasicMaterial({ map: screen('scanner') }));
    scr.position.set(0, 1.21, 0.09);
    scr.rotation.x = -0.5;
    kiosk.add(scr);
    kiosk.position.set(k.x + 0.15, 0, shelfZ + 0.15);
    root.add(kiosk);
    signPanel(root, 'WELCOME', `${store} · scan your pass`, 1.3, 2.85, backZ + 0.06, 2.6);
    // a stack of baskets by the door, and the offers shelves along the wall
    const red = new THREE.MeshStandardMaterial({ color: '#c62828', roughness: 0.45 });
    for (let i = 0; i < 6; i++) box(0.42, 0.04, 0.3, red, 1.0, 0.02 + i * 0.05, backZ + 0.7, root);
    box(0.4, 0.2, 0.28, red, 1.0, 0.38, backZ + 0.7, root);
    for (let i = 0; i < 3; i++) gondola(root, inst, M, 3.2 + i * 1.35, backZ + 0.3, 1.33, 700 + i, 'grocery');
    signPanel(root, 'OFFERS', 'buy 2 get 1 · this week', 4.55, 2.45, backZ + 0.06, 2.0);
    box(1.6, 0.01, 1.0, new THREE.MeshStandardMaterial({ color: '#3b3a36', roughness: 1 }), doorX, 0.005, backZ + 0.8, root);
    actZ = shelfZ + 0.62;
  } else if (kind === 'billing') {
    // two checkout counters; customers stop at image x = 170 (till 1) and pay facing the cashier
    for (const [i, ix] of [
      [0, 170],
      [1, 470],
    ] as const) {
      const p = at(ix, 250 + 0.5 * 178);
      const c = new THREE.Group();
      box(1.9, 0.9, 0.62, M.laminate, 0, 0.45, 0, c);
      box(1.9, 0.03, 0.64, M.steel, 0, 0.915, 0, c);
      box(1.2, 0.02, 0.45, M.black, -0.3, 0.935, 0.02, c);               // belt
      box(0.06, 0.4, 0.03, M.darkMetal, 0.55, 1.12, -0.1, c);             // monitor arm
      const mon = box(0.42, 0.3, 0.04, M.black, 0.55, 1.38, -0.1, c);
      mon.rotation.y = Math.PI;
      const scr = new THREE.Mesh(new THREE.PlaneGeometry(0.38, 0.26), new THREE.MeshBasicMaterial({ map: screen('till', i + 1) }));
      scr.position.set(0.55, 1.38, -0.125);
      scr.rotation.y = Math.PI;
      c.add(scr);
      box(0.08, 0.12, 0.16, M.black, 0.15, 0.99, 0.18, c);                // card machine
      // the till number on a pole
      const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.02, 1.2, 8), M.steel);
      pole.position.set(0.9, 1.5, -0.25);
      c.add(pole);
      const lamp = box(0.32, 0.22, 0.06, new THREE.MeshStandardMaterial({ color: '#ffffff', emissive: i ? '#ffffff' : '#ffffff', emissiveIntensity: 0.4, map: sign(`TILL ${i + 1}`) }), 0.9, 2.15, -0.25, c);
      lamp.castShadow = false;
      c.position.set(p.x + 0.25, 0, shelfZ - 0.05);
      root.add(c);
      // the cashier behind the counter
      const look = lookFor(9000 + i, i ? [40, 90, 160] : [150, 40, 50]);
      look.top = 'shirt';
      const cashier = new Person(look, 1.68 + i * 0.07, 1);
      extra.push(cashier);
      root.add(cashier.group);
      const base = new THREE.Vector3(p.x + 0.45, 0, shelfZ - 0.75);
      ticks.push((t) => cashier.update(mannequinJoints(base, cashier.S, 0, t + i * 1.7), 0));
      // impulse rack at the end of the counter
      const rack = new THREE.Group();
      rack.scale.set(1, 0.7, 0.6);
      rack.position.set(p.x - 0.95, 0, shelfZ - 0.05);
      rack.updateMatrix();
      inst.xf.copy(rack.matrix);
      gondola(rack, inst, M, 0, 0, 0.5, 900 + i, 'grocery');
      inst.xf.identity();
      root.add(rack);
    }
    for (let i = -4; i <= 4; i++) gondola(root, inst, M, i * 1.35, backZ + 0.3, 1.33, 600 + i, 'grocery');
    signPanel(root, 'BILLING', 'pay here · UPI · cards', -0.2, 2.75, backZ + 0.6, 2.4);
    actZ = shelfZ + 0.55;
  }

  inst.build(root);
  const corner = new THREE.PerspectiveCamera(62, IMG_W / IMG_H, 0.1, 60);
  corner.position.set(-5.6, 3.15, actZ + 2.6);
  corner.lookAt(0.6, 0.6, actZ - 0.4);
  corner.updateMatrixWorld(true);
  const over = new THREE.PerspectiveCamera(78, IMG_W / IMG_H, 0.1, 60);
  over.position.set(0, 3.3, actZ + 1.6);
  over.lookAt(0, 0, actZ - 0.2);
  over.updateMatrixWorld(true);
  const angles = { front: camera, corner, overhead: over };
  // static scenery never moves: skip its matrix updates every frame
  root.updateMatrixWorld(true);

  return {
    scene,
    camera,
    angles,
    ref,
    actZ,
    tick: (t) => ticks.forEach((f) => f(t)),
    dispose() {
      extra.forEach((e) => e.dispose());
      scene.traverse((o) => {
        const m = o as THREE.Mesh;
        if (m.isMesh) {
          m.geometry.dispose();
          const mm = m.material as THREE.Material | THREE.Material[];
          (Array.isArray(mm) ? mm : [mm]).forEach((x) => x.dispose());
        }
      });
    },
  };
}

/** A standing person's joints (mannequin, cashier), with a little working movement when t is given. */
export function mannequinJoints(base: THREE.Vector3, S: number, yaw: number, t?: number) {
  const c = Math.cos(yaw);
  const s = Math.sin(yaw);
  const work = t === undefined ? 0 : 1;
  const ph = t ?? 0;
  const local: [number, number, number][] = [
    [0, 0.05, -0.42], [0.02, 0.04, -0.44], [-0.02, 0.04, -0.44], [0.045, 0, -0.43], [-0.045, 0, -0.43],
    [0.11, 0, -0.3], [-0.11, 0, -0.3],
    [0.14, 0.02 + 0.04 * work, -0.15], [-0.14, 0.02 + 0.04 * work, -0.15],
    [0.12 - 0.04 * work, 0.04 + 0.16 * work, -0.02 - 0.06 * work + 0.015 * work * Math.sin(ph * 2.1)],
    [-0.12 + 0.03 * work, 0.04 + 0.18 * work + 0.03 * work * Math.sin(ph * 1.3), -0.03 - 0.07 * work],
    [0.07, 0, 0], [-0.07, 0, 0], [0.075, 0.01, 0.24], [-0.075, 0.01, 0.24], [0.08, -0.02, 0.47], [-0.08, -0.02, 0.47],
  ];
  const hip = 0.505;
  return local.map(([l, f, y]) => new THREE.Vector3(base.x + (l * c + f * s) * S, (hip - y) * S, base.z + (f * c - l * s) * S));
}

/** The shared reflection environment (one per renderer). */
export function environment(renderer: THREE.WebGLRenderer) {
  const pm = new THREE.PMREMGenerator(renderer);
  const t = pm.fromScene(new RoomEnvironment(), 0.04).texture;
  pm.dispose();
  return t;
}
