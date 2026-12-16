/** Procedural textures (no image files to download): floor tiles, product labels, signs, screens. */
import * as THREE from 'three';

export function rng(seed: number) {
  let s = seed >>> 0 || 1;
  return () => {
    s ^= s << 13;
    s >>>= 0;
    s ^= s >>> 17;
    s ^= s << 5;
    s >>>= 0;
    return s / 4294967296;
  };
}

function canvas(w: number, h: number): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  return [c, c.getContext('2d')!];
}

function tex(c: HTMLCanvasElement, srgb = true, repeat?: [number, number]) {
  const t = new THREE.CanvasTexture(c);
  if (srgb) t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 4;
  if (repeat) {
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.repeat.set(...repeat);
  }
  return t;
}

const cache = new Map<string, THREE.Texture>();
function cached(key: string, make: () => THREE.Texture) {
  let t = cache.get(key);
  if (!t) {
    t = make();
    cache.set(key, t);
  }
  return t;
}

/** Polished vinyl floor tiles with grout lines and a little wear. One tile = 1/4 of the texture. */
export function floorTiles(base = '#d9d4c7', grout = '#a8a294') {
  return cached(`floor${base}${grout}`, () => {
    const [c, g] = canvas(512, 512);
    const r = rng(7);
    for (let i = 0; i < 4; i++)
      for (let j = 0; j < 4; j++) {
        const v = (r() - 0.5) * 14;
        const col = new THREE.Color(base);
        col.offsetHSL(0, 0, v / 255);
        g.fillStyle = `#${col.getHexString()}`;
        g.fillRect(i * 128, j * 128, 128, 128);
        for (let k = 0; k < 120; k++) {
          g.fillStyle = `rgba(${r() < 0.5 ? '0,0,0' : '255,255,255'},${0.02 + r() * 0.03})`;
          g.fillRect(i * 128 + r() * 128, j * 128 + r() * 128, 1 + r() * 4, 1 + r() * 4);
        }
      }
    g.strokeStyle = grout;
    g.lineWidth = 3;
    for (let i = 0; i <= 4; i++) {
      g.beginPath();
      g.moveTo(i * 128, 0);
      g.lineTo(i * 128, 512);
      g.moveTo(0, i * 128);
      g.lineTo(512, i * 128);
      g.stroke();
    }
    return tex(c, true, [1, 1]);
  });
}

/** Floor roughness: grout and scuffs are duller than the polished tile. */
export function floorRough() {
  return cached('floorRough', () => {
    const [c, g] = canvas(256, 256);
    const r = rng(9);
    g.fillStyle = '#5a5a5a';
    g.fillRect(0, 0, 256, 256);
    for (let k = 0; k < 500; k++) {
      g.fillStyle = `rgba(255,255,255,${0.05 + r() * 0.1})`;
      g.fillRect(r() * 256, r() * 256, 2 + r() * 10, 1 + r() * 3);
    }
    g.strokeStyle = '#e6e6e6';
    g.lineWidth = 2;
    for (let i = 0; i <= 4; i++) {
      g.beginPath();
      g.moveTo(i * 64, 0);
      g.lineTo(i * 64, 256);
      g.moveTo(0, i * 64);
      g.lineTo(256, i * 64);
      g.stroke();
    }
    return tex(c, false, [1, 1]);
  });
}

/**
 * A sheet of product-label designs in a 4 x 4 grid (packets, boxes, bottles). Products pick one cell by UV
 * offset and get tinted per instance, so a shelf looks varied from one texture.
 */
export function labelAtlas() {
  return cached('labels', () => {
    const [c, g] = canvas(1024, 1024);
    const r = rng(21);
    const palette = ['#f2c14e', '#e63946', '#2a9d8f', '#f4a261', '#264653', '#ffffff', '#8ecae6', '#ffb703', '#6a994e', '#bc4749'];
    const words = ['MASALA', 'ATTA', 'DAL', 'CHAI', 'RICE', 'SOAP', 'OIL', 'GHEE', 'BISCUIT', 'NAMKEEN', 'COFFEE', 'JAM', 'NOODLES', 'SALT', 'SUGAR', 'POHA'];
    for (let i = 0; i < 16; i++) {
      const x = (i % 4) * 256;
      const y = Math.floor(i / 4) * 256;
      const p = () => palette[Math.floor(r() * palette.length)];
      g.fillStyle = '#f4f1ea';
      g.fillRect(x, y, 256, 256);
      g.fillStyle = p();
      g.fillRect(x, y, 256, 70 + r() * 40);
      g.fillStyle = p();
      g.beginPath();
      g.ellipse(x + 128, y + 150, 70 + r() * 30, 40 + r() * 20, 0, 0, Math.PI * 2);
      g.fill();
      g.fillStyle = 'rgba(0,0,0,0.75)';
      g.font = `bold ${34 + Math.floor(r() * 10)}px sans-serif`;
      g.textAlign = 'center';
      g.fillText(words[i], x + 128, y + 160);
      g.fillStyle = p();
      g.fillRect(x, y + 220, 256, 36);
      g.fillStyle = 'rgba(255,255,255,0.8)';
      g.font = 'bold 22px sans-serif';
      g.fillText(`${Math.floor(20 + r() * 400)}g`, x + 200, y + 246);
    }
    return tex(c);
  });
}

/** A section sign: dark panel, light text. */
export function sign(text: string, sub = '', bg = '#1d2a33', fg = '#f6f1e7', accent = '#c8391c') {
  return cached(`sign${text}${sub}${bg}`, () => {
    const [c, g] = canvas(1024, 256);
    g.fillStyle = bg;
    g.fillRect(0, 0, 1024, 256);
    g.fillStyle = accent;
    g.fillRect(0, 0, 18, 256);
    g.fillStyle = fg;
    g.textAlign = 'left';
    g.font = 'bold 120px sans-serif';
    g.fillText(text, 60, 150);
    if (sub) {
      g.globalAlpha = 0.75;
      g.font = '48px sans-serif';
      g.fillText(sub, 64, 222);
    }
    return tex(c);
  });
}

/** Price strip along a shelf edge. */
export function priceStrip() {
  return cached('strip', () => {
    const [c, g] = canvas(512, 32);
    g.fillStyle = '#f5d33d';
    g.fillRect(0, 0, 512, 32);
    g.fillStyle = '#1b1b1b';
    g.font = 'bold 20px monospace';
    for (let x = 8; x < 512; x += 64) g.fillText(`₹${(x * 7) % 499}`, x, 23);
    return tex(c, true, [3, 1]);
  });
}

/** Screens: a till, a TV showing a bright advert, a pass scanner. */
export function screen(kind: 'till' | 'tv' | 'scanner', seed = 1) {
  return cached(`screen${kind}${seed}`, () => {
    const [c, g] = canvas(256, 160);
    const r = rng(seed * 31);
    if (kind === 'tv') {
      const grd = g.createLinearGradient(0, 0, 256, 160);
      grd.addColorStop(0, `hsl(${Math.floor(r() * 360)},70%,55%)`);
      grd.addColorStop(1, `hsl(${Math.floor(r() * 360)},70%,25%)`);
      g.fillStyle = grd;
      g.fillRect(0, 0, 256, 160);
      g.fillStyle = 'rgba(255,255,255,0.9)';
      g.font = 'bold 30px sans-serif';
      g.fillText(['4K ULTRA', 'SALE 30%', 'NEW', 'SMART TV'][seed % 4], 20, 90);
    } else if (kind === 'till') {
      g.fillStyle = '#0f2233';
      g.fillRect(0, 0, 256, 160);
      g.fillStyle = '#3ad0a0';
      g.fillRect(10, 10, 236, 22);
      g.fillStyle = '#cfe3f0';
      for (let i = 0; i < 6; i++) g.fillRect(14, 44 + i * 17, 120 + r() * 100, 8);
    } else {
      g.fillStyle = '#0d1a12';
      g.fillRect(0, 0, 256, 160);
      g.fillStyle = '#39e27a';
      g.font = 'bold 34px sans-serif';
      g.fillText('SCAN PASS', 24, 70);
      g.strokeStyle = '#39e27a';
      g.lineWidth = 6;
      g.strokeRect(80, 92, 96, 52);
    }
    return tex(c);
  });
}

/** Bright street outside the entrance glass (blurred: it is far out of focus). */
export function street() {
  return cached('street', () => {
    const [c, g] = canvas(512, 256);
    const grd = g.createLinearGradient(0, 0, 0, 256);
    grd.addColorStop(0, '#dfe9f2');
    grd.addColorStop(0.55, '#f4efe2');
    grd.addColorStop(0.56, '#9a9486');
    grd.addColorStop(1, '#7d776c');
    g.fillStyle = grd;
    g.fillRect(0, 0, 512, 256);
    const r = rng(3);
    g.filter = 'blur(6px)';
    for (let i = 0; i < 9; i++) {
      g.fillStyle = `hsl(${Math.floor(r() * 360)},35%,${45 + r() * 30}%)`;
      g.fillRect(r() * 512, 40 + r() * 60, 40 + r() * 120, 60 + r() * 50);
    }
    g.fillStyle = '#5c7a4a';
    for (let i = 0; i < 5; i++) {
      g.beginPath();
      g.arc(r() * 512, 60 + r() * 30, 25 + r() * 25, 0, Math.PI * 2);
      g.fill();
    }
    return tex(c);
  });
}

/** Fine cloth weave as a bump map for clothes. */
export function weave() {
  return cached('weave', () => {
    const [c, g] = canvas(64, 64);
    g.fillStyle = '#808080';
    g.fillRect(0, 0, 64, 64);
    for (let y = 0; y < 64; y += 2) {
      g.fillStyle = y % 4 ? '#8c8c8c' : '#747474';
      g.fillRect(0, y, 64, 1);
    }
    for (let x = 0; x < 64; x += 2) {
      g.fillStyle = 'rgba(0,0,0,0.08)';
      g.fillRect(x, 0, 1, 64);
    }
    return tex(c, false, [6, 6]);
  });
}
