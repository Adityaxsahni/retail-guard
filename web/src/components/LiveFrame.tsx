"use client";

import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";

import { useSession } from "@/lib/session";
import type { Feed, View } from "@/lib/sim3d/engine";
import type { LiveFeed } from "@/lib/sim3d/feed";
import type { Angle } from "@/lib/sim3d/world-angles";
import type { Scene } from "@/lib/types";

/** Which overlay layers are drawn over camera pictures. Kept per device (localStorage). */
export interface Layers {
  boxes: boolean;
  body: boolean;
  labels: boolean;
}

const KEY = "rg.layers";
const DEFAULT_LAYERS: Layers = { boxes: true, body: true, labels: true };
const listeners = new Set<() => void>();
let cached: { raw: string | null; value: Layers } | null = null;

function readLayers(): Layers {
  const raw = typeof window === "undefined" ? null : window.localStorage.getItem(KEY);
  if (cached && cached.raw === raw) return cached.value;
  let value = DEFAULT_LAYERS;
  try {
    if (raw) value = { ...DEFAULT_LAYERS, ...(JSON.parse(raw) as Partial<Layers>) };
  } catch {
    /* keep defaults */
  }
  cached = { raw, value };
  return value;
}

export function useLayers(): [Layers, (patch: Partial<Layers>) => void] {
  const layers = useSyncExternalStore(
    (cb) => {
      listeners.add(cb);
      return () => listeners.delete(cb);
    },
    readLayers,
    () => DEFAULT_LAYERS,
  );
  const set = useCallback((patch: Partial<Layers>) => {
    window.localStorage.setItem(KEY, JSON.stringify({ ...readLayers(), ...patch }));
    listeners.forEach((l) => l());
  }, []);
  return [layers, set];
}

const COLOR = { person: "#f5c542", product: "#34d17a", bag: "#4aa8ff", watch: "#ff5a36" };

/** Toggle buttons for the overlay layers, with a colour legend. */
export function LayerToggles() {
  const [layers, set] = useLayers();
  const items: [keyof Layers, string][] = [
    ["boxes", "boxes"],
    ["body", "body keypoints"],
    ["labels", "labels"],
  ];
  return (
    <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Overlay layers">
      {items.map(([k, label]) => (
        <button
          key={k}
          type="button"
          aria-pressed={layers[k]}
          onClick={() => set({ [k]: !layers[k] })}
          className={`rounded-full px-3 py-1 text-xs font-medium transition ${
            layers[k] ? "bg-foreground text-background" : "border border-foreground/20 text-ink-soft"
          }`}
        >
          {label}
        </button>
      ))}
      <span className="meta flex flex-wrap items-center gap-3 pl-1">
        {(
          [
            ["person", COLOR.person],
            ["product", COLOR.product],
            ["bag", COLOR.bag],
          ] as const
        ).map(([n, c]) => (
          <span key={n} className="flex items-center gap-1">
            <span aria-hidden className="inline-block size-2.5 rounded-sm" style={{ background: c }} />
            {n}
          </span>
        ))}
      </span>
    </div>
  );
}

const BONES: [number, number][] = [
  [5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
];

/** SVG overlay for one frame's detections. Scales like the picture under it (object-cover = slice). */
export function SceneOverlay({ scene, layers, compact = false }: { scene: Scene; layers: Layers; compact?: boolean }) {
  // stroke and text sizes in frame pixels; tiles show a 640 px frame at ~350 px, so draw ~1.8x
  const s = (Math.max(scene.w, 1) / 640) * 1.8;
  const fs = (compact ? 13 : 9) * s;
  return (
    <svg
      viewBox={`0 0 ${scene.w} ${scene.h}`}
      preserveAspectRatio="xMidYMid slice"
      className="pointer-events-none absolute inset-0 h-full w-full"
      aria-hidden
    >
      {layers.body &&
        scene.people.map((p) => (
          <g key={`k${p.id}`}>
            {BONES.map(([a, b]) => {
              const A = p.kpts[a];
              const B = p.kpts[b];
              return A && B ? (
                <line key={`${a}-${b}`} x1={A[0]} y1={A[1]} x2={B[0]} y2={B[1]} stroke="#fff" strokeOpacity={0.9} strokeWidth={2.2 * s} strokeLinecap="round" />
              ) : null;
            })}
            {p.kpts.map((k, i) => (k ? <circle key={i} cx={k[0]} cy={k[1]} r={2.6 * s} fill={p.watch ? COLOR.watch : COLOR.person} /> : null))}
          </g>
        ))}
      {layers.boxes &&
        scene.people.map((p) => {
          const [x1, y1, x2, y2] = p.box;
          const c = p.watch ? COLOR.watch : COLOR.person;
          return (
            <g key={`b${p.id}`}>
              <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill="none" stroke={c} strokeWidth={(p.watch ? 2.4 : 1.4) * s} rx={3 * s} />
              {layers.labels && (
                <text x={x1 + 2 * s} y={Math.max(fs, y1 - 3 * s)} fontSize={fs} fill={c} fontFamily="ui-monospace, monospace" paintOrder="stroke" stroke="#000" strokeWidth={2.5 * s}>
                  {`#${p.id}${p.visitor ? ` · ${p.visitor}` : ""}${p.watch ? " · watch" : ""}`}
                </text>
              )}
            </g>
          );
        })}
      {layers.boxes &&
        scene.objects.map((o, i) => {
          const [x1, y1, x2, y2] = o.box;
          const c = o.label === "bag" ? COLOR.bag : COLOR.product;
          const held = o.held_by !== undefined;
          const rel = held ? ` → #${o.held_by}` : o.carried_by !== undefined ? ` → #${o.carried_by}` : "";
          return (
            <g key={`o${i}`}>
              <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill={c} fillOpacity={held ? 0.18 : 0.06} stroke={c} strokeWidth={(held ? 2.2 : 1.2) * s} rx={2 * s} />
              {layers.labels && (
                <text x={x1} y={y2 + fs} fontSize={fs * 0.9} fill={c} fontFamily="ui-monospace, monospace" paintOrder="stroke" stroke="#000" strokeWidth={2.5 * s}>
                  {`${o.label}${rel}`}
                </text>
              )}
            </g>
          );
        })}
    </svg>
  );
}

/**
 * A simulated camera drawn as a 3D store by the page's WebGL engine (lib/sim3d), at the screen's frame rate.
 * The canvas is 16:9 and cropped to the tile like the camera picture.
 */
export function Camera3D({ feed, code, className = "", compact = false, badge, showFps = false, angle = "front" }: { feed: Feed; code: string; className?: string; compact?: boolean; badge?: string; showFps?: boolean; angle?: Angle }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const viewRef = useRef<View | null>(null);
  useEffect(() => {
    if (viewRef.current) viewRef.current.angle = angle;
  }, [angle]);
  const [layers] = useLayers();
  const layersRef = useRef(layers);
  useEffect(() => {
    layersRef.current = layers;
  }, [layers]);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    let view: View | null = null;
    let io: IntersectionObserver | null = null;
    let alive = true;
    let eng: { add(v: View): void; remove(v: View): void } | null = null;
    import("@/lib/sim3d/engine").then(({ getEngine }) => {
      eng = getEngine();
      if (!alive || !eng) return;
      view = { canvas, feed, code, compact, badge, showFps, layers: () => layersRef.current, visible: true, fps: 0, angle };
      viewRef.current = view;
      eng.add(view);
      io = new IntersectionObserver(([e]) => {
        if (view) view.visible = e.isIntersecting;
      });
      io.observe(canvas);
    });
    return () => {
      alive = false;
      io?.disconnect();
      if (eng && view) eng.remove(view);
    };
    // angle changes are applied to the running view above
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [feed, code, compact, badge, showFps]);
  return <canvas ref={ref} className={`block h-full w-full object-cover ${className}`} />;
}

/**
 * A camera's live picture (heads blurred at the edge) with boxes and body keypoints drawn on top.
 *
 * Simulated cameras are drawn as a 3D store in the browser at the screen's frame rate (the server only sends
 * the shoppers' movement, GET /api/cameras/{code}/motion). A real camera, an older server or a browser without
 * WebGL gets the camera's JPEG frames: it asks for the newest detections, then loads exactly that frame, so
 * boxes and picture always match.
 */
export function LiveFrame({ code, alt, className = "", every = 900, compact = false, showFps = false, angle = "front", focus = null }: { code: string; alt: string; className?: string; every?: number; compact?: boolean; showFps?: boolean; angle?: Angle; focus?: number | null }) {
  const { backend } = useSession();
  const [layers] = useLayers();
  const [frame, setFrame] = useState<{ src: string; scene: Scene | null } | null>(null);
  // null: still finding out; true: 3D view; false: JPEG frames
  const [feed, setFeed] = useState<LiveFeed | null>(null);
  const [use3d, setUse3d] = useState<boolean | null>(null);
  const feedRef = useRef<LiveFeed | null>(null);
  const focusRef = useRef(focus);

  useEffect(() => {
    if (!backend) return;
    let alive = true;
    let f: LiveFeed | null = null;
    const motion = backend.motion?.bind(backend);
    Promise.all([import("@/lib/sim3d/engine"), import("@/lib/sim3d/feed")])
      .then(([{ getEngine }, { LiveFeed }]) => {
        if (!alive) return;
        if (!motion || !getEngine()) {
          setUse3d(false);
          return;
        }
        f = new LiveFeed(code, motion, backend.detections.bind(backend), (ok) => alive && setUse3d(ok)).start();
        f.setFocus(focusRef.current);
        feedRef.current = f;
        setFeed(f);
      })
      .catch(() => alive && setUse3d(false));
    return () => {
      alive = false;
      f?.stop();
    };
  }, [backend, code]);

  useEffect(() => {
    if (!backend || use3d !== false) return;
    let alive = true;
    let last = -1;
    const tick = async () => {
      if (document.visibilityState !== "visible") return;
      try {
        const d = await backend.detections(code);
        if (!alive || d.frame_ts === last) return;
        last = d.frame_ts;
        const src = backend.snapshotUrl(code, d.frame_ts);
        if (!src) return;
        const img = new Image();
        img.onload = () => alive && setFrame({ src, scene: d.scene });
        img.src = src;
      } catch {
        // no detections endpoint (older server) or no frames yet: plain snapshot
        const src = backend.snapshotUrl(code);
        if (alive && src) setFrame((f) => f ?? { src, scene: null });
      }
    };
    tick();
    const t = setInterval(tick, every);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, [backend, code, every, use3d]);

  useEffect(() => {
    focusRef.current = focus;
    feedRef.current?.setFocus(focus);
  }, [focus]);

  if (use3d && feed)
    return (
      <div className={`relative overflow-hidden bg-black ${className}`} role="img" aria-label={`${alt} (simulated camera, drawn in 3D)`}>
        <Camera3D feed={feed} code={code} compact={compact} showFps={showFps} angle={angle} />
      </div>
    );
  if (!frame) return <div className={`animate-pulse bg-surface-2 ${className}`} />;
  return (
    <div className={`relative overflow-hidden bg-black ${className}`}>
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={frame.src} alt={alt} className="h-full w-full object-cover" />
      {frame.scene && <SceneOverlay scene={frame.scene} layers={layers} compact={compact} />}
    </div>
  );
}
