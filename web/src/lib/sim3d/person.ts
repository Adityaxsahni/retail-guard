/**
 * A 3D shopper built from simple solids (no model files): tapered limbs, a shaped torso, clothes, shoes, hair.
 * Posed every frame from the 17 world-space joints of the simulated skeleton.
 */
import * as THREE from 'three';

import { rng, weave } from './textures';

const Y = new THREE.Vector3(0, 1, 0);
const SKIN = ['#8d5a3b', '#a5694a', '#c08159', '#7b4b2e', '#b97a50', '#d39b72', '#6b3f26'];
const HAIR = ['#1a1412', '#120e0c', '#2b1d16', '#3b2a20', '#5a5550', '#1f1a17'];
const PANTS = ['#2b3a55', '#1f2733', '#3a3a3a', '#5b4b3a', '#2f4f6f', '#7a6a55', '#1d1d1d', '#e9e4da'];
const SHOES = ['#1e1e1e', '#4a3526', '#e8e8e8', '#6b6b6b', '#2a2f3a'];

export interface Look {
  skin: THREE.Color;
  hair: THREE.Color;
  shirt: THREE.Color;
  pants: THREE.Color;
  shoes: THREE.Color;
  hairStyle: 'short' | 'long' | 'bun' | 'cap' | 'bald';
  top: 'tee' | 'shirt' | 'kurta';
}

function srgb(c: string | [number, number, number]) {
  return Array.isArray(c) ? new THREE.Color().setRGB(c[0] / 255, c[1] / 255, c[2] / 255, THREE.SRGBColorSpace) : new THREE.Color(c);
}

/** The same identity always looks the same (shirt comes from the simulator, so 2D clips agree). */
export function lookFor(identity: number, shirt: [number, number, number]): Look {
  const r = rng(identity * 2654435761 + 17);
  const pick = <T,>(a: T[]) => a[Math.floor(r() * a.length)];
  const style = pick(['short', 'short', 'long', 'long', 'bun', 'cap', 'short', 'bald'] as const);
  const top = style === 'long' || style === 'bun' ? pick(['kurta', 'kurta', 'tee', 'shirt'] as const) : pick(['tee', 'shirt', 'shirt', 'kurta'] as const);
  const s = srgb(shirt);
  // simulator shirts are saturated primaries: soften them towards fabric colours
  const hsl = { h: 0, s: 0, l: 0 };
  s.getHSL(hsl);
  s.setHSL(hsl.h, hsl.s * 0.62, Math.min(0.62, hsl.l * 0.9 + 0.05));
  return {
    skin: srgb(pick(SKIN)),
    hair: srgb(pick(HAIR)),
    shirt: s,
    pants: srgb(top === 'kurta' ? pick(['#e9e4da', '#d8cfc0', '#2b3a55', '#1d1d1d']) : pick(PANTS)),
    shoes: srgb(pick(SHOES)),
    hairStyle: style,
    top,
  };
}

function seg(mesh: THREE.Object3D, a: THREE.Vector3, b: THREE.Vector3) {
  const d = new THREE.Vector3().subVectors(b, a);
  const len = d.length();
  mesh.position.copy(a).addScaledVector(d, 0.5);
  if (len > 1e-6) mesh.quaternion.setFromUnitVectors(Y, d.multiplyScalar(1 / len));
  mesh.scale.set(1, Math.max(len, 1e-4), 1);
}

/** A torso-shaped solid of revolution (hips -> waist -> chest -> shoulders -> neck), height 1 along +Y. */
function torsoGeometry(S: number, w: number, kurta: boolean) {
  const prof: [number, number][] = [
    [0.0, -0.1],
    [0.085, -0.085],
    [0.104, 0.0],
    [0.098, 0.18],
    [0.088, 0.38],
    [0.096, 0.62],
    [0.108, 0.84],
    [0.112, 0.96],
    [0.088, 1.05],
    [0.05, 1.1],
    [0.0, 1.11],
  ];
  const pts = prof.map(([r, y]) => new THREE.Vector2(r * 1.12 * S * w, y));
  const g = new THREE.LatheGeometry(pts, 28);
  g.scale(1, 1, kurta ? 0.66 : 0.6);
  return g;
}

export class Person {
  group = new THREE.Group();
  S: number;
  look: Look;
  private mats: THREE.Material[] = [];
  private geos: THREE.BufferGeometry[] = [];
  private torso: THREE.Mesh;
  private skirt: THREE.Mesh | null = null;
  private limbs: { mesh: THREE.Mesh; a: number; b: number }[] = [];
  private joints: { mesh: THREE.Mesh; j: number }[] = [];
  private neck: THREE.Mesh;
  private head = new THREE.Group();
  private hands: THREE.Mesh[] = [];
  private feet: THREE.Mesh[] = [];
  private v = Array.from({ length: 6 }, () => new THREE.Vector3());

  constructor(look: Look, S: number, w: number, castShadow = true) {
    this.look = look;
    this.S = S;
    const bump = weave();
    const cloth = (c: THREE.Color) => this.mat(new THREE.MeshStandardMaterial({ color: c, roughness: 0.88, bumpMap: bump, bumpScale: 0.6 }));
    const skin = this.mat(
      new THREE.MeshPhysicalMaterial({ color: look.skin, roughness: 0.52, sheen: 0.5, sheenColor: new THREE.Color('#ff9f80'), sheenRoughness: 0.6, clearcoat: 0.08 }),
    );
    const shirt = cloth(look.shirt);
    const pants = cloth(look.pants);
    const shoes = this.mat(new THREE.MeshStandardMaterial({ color: look.shoes, roughness: 0.45, metalness: 0.05 }));
    const hair = this.mat(new THREE.MeshStandardMaterial({ color: look.hair, roughness: 0.55 }));
    const kurta = look.top === 'kurta';

    this.torso = new THREE.Mesh(this.geo(torsoGeometry(S, w, kurta)), shirt);
    this.group.add(this.torso);
    if (kurta) {
      // long tunic: a flared skirt from the hips to just above the knees
      const g = new THREE.CylinderGeometry(0.1 * S * w, 0.125 * S * w, 1, 24, 1, true);
      g.translate(0, -0.5, 0);
      g.scale(1, 1, 0.72);
      this.skirt = new THREE.Mesh(this.geo(g), this.mat(new THREE.MeshStandardMaterial({ color: look.shirt, roughness: 0.9, bumpMap: bump, bumpScale: 0.6, side: THREE.DoubleSide })));
      this.group.add(this.skirt);
    }
    const limb = (rTop: number, rBot: number, m: THREE.Material, a: number, b: number) => {
      const g = new THREE.CylinderGeometry(rBot * S, rTop * S, 1, 14, 1, true);
      const mesh = new THREE.Mesh(this.geo(g), m);
      this.limbs.push({ mesh, a, b });
      this.group.add(mesh);
    };
    const ball = (r: number, m: THREE.Material, j: number) => {
      const mesh = new THREE.Mesh(this.geo(new THREE.SphereGeometry(r * S, 14, 10)), m);
      this.joints.push({ mesh, j });
      this.group.add(mesh);
    };
    const sleeve = look.top === 'tee' ? skin : shirt;
    // arms: shoulder (5/6) -> elbow (7/8) -> wrist (9/10)
    for (const [sh, el, wr] of [
      [5, 7, 9],
      [6, 8, 10],
    ]) {
      limb(0.036, 0.03, shirt, sh, el);
      limb(0.028, 0.021, look.top === 'shirt' ? shirt : skin, el, wr);
      ball(0.037, shirt, sh);
      ball(0.029, look.top === 'shirt' ? shirt : sleeve, el);
    }
    // legs: hip (11/12) -> knee (13/14) -> ankle (15/16)
    for (const [hp, kn, an] of [
      [11, 13, 15],
      [12, 14, 16],
    ]) {
      limb(0.06, 0.042, pants, hp, kn);
      limb(0.04, 0.03, pants, kn, an);
      ball(0.058, pants, hp);
      ball(0.041, pants, kn);
    }
    for (let i = 0; i < 2; i++) {
      const hand = new THREE.Mesh(this.geo(new THREE.SphereGeometry(0.027 * S, 12, 8)), skin);
      hand.scale.set(0.8, 1.35, 0.55);
      this.hands.push(hand);
      this.group.add(hand);
      const g = new THREE.SphereGeometry(0.032 * S, 14, 8);
      g.scale(1, 0.62, 2.3);
      g.translate(0, 0, 0.03 * S);
      const foot = new THREE.Mesh(this.geo(g), shoes);
      this.feet.push(foot);
      this.group.add(foot);
    }
    this.neck = new THREE.Mesh(this.geo(new THREE.CylinderGeometry(0.026 * S, 0.03 * S, 1, 12, 1, true)), skin);
    this.group.add(this.neck);

    // head: a slightly long ellipsoid, nose, ears, hair (pixelated in the view, like the real camera boxes)
    const hg = new THREE.SphereGeometry(0.06 * S, 24, 18);
    hg.scale(0.88, 1.1, 0.98);
    this.head.add(new THREE.Mesh(this.geo(hg), skin));
    const nose = new THREE.Mesh(this.geo(new THREE.SphereGeometry(0.012 * S, 8, 6)), skin);
    nose.scale.set(0.8, 1.1, 1.2);
    nose.position.set(0, -0.006 * S, 0.058 * S);
    this.head.add(nose);
    for (const s of [-1, 1]) {
      const ear = new THREE.Mesh(this.geo(new THREE.SphereGeometry(0.013 * S, 8, 6)), skin);
      ear.scale.set(0.5, 1.2, 0.9);
      ear.position.set(s * 0.053 * S, 0, -0.004 * S);
      this.head.add(ear);
    }
    if (look.hairStyle !== 'bald') {
      const cap = new THREE.SphereGeometry(0.064 * S, 24, 14, 0, Math.PI * 2, 0, Math.PI * 0.56);
      cap.scale(0.92, 1.1, 1.04);
      const m = new THREE.Mesh(this.geo(cap), hair);
      m.rotation.x = -0.32;
      m.position.set(0, 0.006 * S, -0.006 * S);
      this.head.add(m);
    }
    if (look.hairStyle === 'long') {
      const g = new THREE.CapsuleGeometry(0.05 * S, 0.12 * S, 6, 14);
      g.scale(1.05, 1, 0.45);
      const m = new THREE.Mesh(this.geo(g), hair);
      m.position.set(0, -0.07 * S, -0.04 * S);
      this.head.add(m);
    } else if (look.hairStyle === 'bun') {
      const m = new THREE.Mesh(this.geo(new THREE.SphereGeometry(0.03 * S, 12, 10)), hair);
      m.position.set(0, 0.03 * S, -0.068 * S);
      this.head.add(m);
    } else if (look.hairStyle === 'cap') {
      const capMat = this.mat(new THREE.MeshStandardMaterial({ color: look.shirt.clone().offsetHSL(0.5, 0, 0), roughness: 0.8 }));
      const crown = new THREE.SphereGeometry(0.067 * S, 20, 12, 0, Math.PI * 2, 0, Math.PI * 0.5);
      crown.scale(0.95, 0.85, 1.05);
      const c = new THREE.Mesh(this.geo(crown), capMat);
      c.position.y = 0.012 * S;
      this.head.add(c);
      const brim = new THREE.CylinderGeometry(0.05 * S, 0.05 * S, 0.006 * S, 16, 1, false, -Math.PI / 2, Math.PI);
      brim.scale(1, 1, 1.5);
      const b = new THREE.Mesh(this.geo(brim), capMat);
      b.position.set(0, 0.014 * S, 0.05 * S);
      this.head.add(b);
    }
    this.group.add(this.head);
    this.group.traverse((o) => {
      if ((o as THREE.Mesh).isMesh) {
        o.castShadow = castShadow;
        o.receiveShadow = true;
      }
    });
  }

  private mat<T extends THREE.Material>(m: T) {
    this.mats.push(m);
    return m;
  }

  private geo<T extends THREE.BufferGeometry>(g: T) {
    this.geos.push(g);
    return g;
  }

  /** Head centre (world) and radius, for the head pixelation and the overlay. */
  headCenter = new THREE.Vector3();
  headRadius = 0;

  /**
   * Pose the body. `J`: the 17 joints in world space; `yaw`: which way the person faces (radians about +Y,
   * 0 = towards the camera, the simulator's theta).
   */
  update(J: THREE.Vector3[], yaw: number) {
    const S = this.S;
    const [hipC, shC, up, side, fwd, tmp] = this.v;
    hipC.addVectors(J[11], J[12]).multiplyScalar(0.5);
    shC.addVectors(J[5], J[6]).multiplyScalar(0.5);
    up.subVectors(shC, hipC);
    const spine = up.length();
    up.normalize();
    side.subVectors(J[5], J[6]);
    side.addScaledVector(up, -side.dot(up)).normalize();
    fwd.crossVectors(side, up).normalize();
    // torso: Y along the spine, X to the person's left, Z forward
    const m = new THREE.Matrix4().makeBasis(side, up, fwd);
    this.torso.quaternion.setFromRotationMatrix(m);
    this.torso.position.copy(hipC);
    this.torso.scale.set(1, spine, 1);
    if (this.skirt) {
      this.skirt.quaternion.copy(this.torso.quaternion);
      this.skirt.position.copy(hipC).addScaledVector(up, -0.01 * S);
      const knee = (J[13].y + J[14].y) / 2;
      this.skirt.scale.set(1, Math.max(0.05, hipC.y - knee - 0.04 * S), 1);
    }
    for (const { mesh, a, b } of this.limbs) seg(mesh, J[a], J[b]);
    for (const { mesh, j } of this.joints) mesh.position.copy(J[j]);
    for (let i = 0; i < 2; i++) {
      const wr = J[9 + i];
      const el = J[7 + i];
      tmp.subVectors(wr, el).normalize();
      this.hands[i].position.copy(wr).addScaledVector(tmp, 0.03 * S);
      this.hands[i].quaternion.setFromUnitVectors(Y, tmp);
      const an = J[15 + i];
      this.feet[i].position.set(an.x, Math.max(0.018 * S, an.y - 0.03 * S), an.z);
      this.feet[i].rotation.set(0, yaw, 0);
    }
    // head centre: between the ears, a little up; the neck joins it to the shoulders
    this.headCenter.addVectors(J[3], J[4]).multiplyScalar(0.5).addScaledVector(up, 0.012 * S);
    this.headRadius = 0.075 * S;
    this.head.position.copy(this.headCenter);
    this.head.rotation.set(0, yaw, 0);
    const neckTop = tmp.copy(this.headCenter).addScaledVector(up, -0.045 * S);
    seg(this.neck, tmp.clone().copy(shC).addScaledVector(up, 0.02 * S), neckTop);
  }

  dispose() {
    this.group.removeFromParent();
    this.geos.forEach((g) => g.dispose());
    this.mats.forEach((m) => m.dispose());
  }
}
