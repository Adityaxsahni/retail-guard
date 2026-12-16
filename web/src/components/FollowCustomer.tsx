"use client";

import { useEffect, useState } from "react";

import { clock } from "@/lib/format";
import { usePoll } from "@/lib/session";
import type { Journey } from "@/lib/sim3d/types";
import { ANGLES, type Angle } from "@/lib/sim3d/world-angles";
import type { Camera } from "@/lib/types";

import { LiveFrame } from "./LiveFrame";

const iso = (t: number) => new Date(t * 1000).toISOString();
const hms = (t: number) => new Date(t * 1000).toLocaleTimeString("en-IN", { hour: "numeric", minute: "2-digit", second: "2-digit", hour12: true, timeZone: "Asia/Kolkata" }).toLowerCase();

/** Where a shopper is at time `now`: on a camera, walking between two, or gone. */
function whereNow(j: Journey, now: number) {
  const cur = j.path.find((p) => p.t0 <= now && now <= p.t1);
  if (cur) return { seg: cur, state: "on" as const };
  const next = j.path.find((p) => p.t0 > now);
  if (next) return { seg: next, state: now < j.path[0].t0 ? ("coming" as const) : ("between" as const) };
  return { seg: j.path[j.path.length - 1], state: "left" as const };
}

/**
 * Follow one shopper from the mall corridor to the till and out: the view switches to whichever camera they
 * are on, with them outlined, and a timeline of every camera that saw them. Simulated store only.
 */
export function FollowCustomer({ cams }: { cams: Camera[] }) {
  const list = usePoll((b) => (b.journeys ? b.journeys().then((d) => ({ ...d, got: Date.now() / 1000 })) : Promise.resolve(null)), [], 3000);
  const [pick, setPick] = useState<number | null>(null);
  const [angle, setAngle] = useState<Angle>("front");
  const [clientNow, setClientNow] = useState(() => Date.now() / 1000);
  useEffect(() => {
    const t = setInterval(() => setClientNow(Date.now() / 1000), 500);
    return () => clearInterval(t);
  }, []);
  const d = list.data;
  if (!d) return null;
  const now = d.now + (clientNow - d.got);
  const name = (code: string) => cams.find((c) => c.code === code)?.name ?? code;
  const inStore = d.journeys.filter((j) => j.start <= now + 3 && j.end >= now - 90).slice(-14);
  const j = d.journeys.find((x) => x.track_id === pick) ?? null;
  const w = j ? whereNow(j, now) : null;

  return (
    <section aria-labelledby="follow" className="space-y-3">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 id="follow" className="label-mono">
          follow a customer · {inStore.filter((x) => x.end >= now).length} in the mall now
        </h2>
        <p className="meta">same person id on every camera, from the mall corridor to the till and out</p>
      </div>
      <ul className="flex flex-wrap gap-2">
        {inStore.map((x) => {
          const wn = whereNow(x, now);
          const gone = wn.state === "left";
          return (
            <li key={x.track_id}>
              <button
                type="button"
                aria-pressed={pick === x.track_id}
                onClick={() => setPick(pick === x.track_id ? null : x.track_id)}
                className={`rounded-full px-3 py-1.5 text-xs font-medium transition ${
                  pick === x.track_id ? "bg-foreground text-background" : "border border-foreground/20 hover:border-foreground"
                } ${gone ? "opacity-50" : ""}`}
              >
                #{x.track_id}
                {x.customer_code ? ` · ${x.customer_code}` : ""} · {gone ? "left" : wn.state === "on" ? name(wn.seg.camera).toLowerCase() : wn.state === "coming" ? "arriving" : "walking"}
              </button>
            </li>
          );
        })}
      </ul>
      {j && w && (
        <div className="grid gap-3 lg:grid-cols-[1.7fr_1fr]">
          <div className="overflow-hidden rounded-2xl border border-border bg-surface">
            <div className="relative">
              <LiveFrame key={w.seg.camera} code={w.seg.camera} alt={`Following shopper ${j.track_id} on ${name(w.seg.camera)}`} className="aspect-video w-full" showFps angle={angle} focus={j.track_id} />
              {w.state !== "on" && (
                <span className="absolute bottom-3 left-1/2 -translate-x-1/2 rounded-full bg-background/95 px-3 py-1 text-xs font-medium">
                  {w.state === "left" ? `left at ${clock(iso(w.seg.t1))}` : `walking to ${name(w.seg.camera)} · ${Math.max(0, Math.round(w.seg.t0 - now))} s`}
                </span>
              )}
            </div>
            <div className="flex flex-wrap items-center gap-2 p-3">
              {ANGLES.map((a) => (
                <button
                  key={a.id}
                  type="button"
                  aria-pressed={angle === a.id}
                  onClick={() => setAngle(a.id)}
                  className={`rounded-full px-3 py-1 text-xs font-medium ${angle === a.id ? "bg-foreground text-background" : "border border-foreground/20"}`}
                >
                  {a.label}
                </button>
              ))}
            </div>
          </div>
          <ol className="space-y-1.5 rounded-2xl border border-border bg-surface p-4" aria-label={`Path of shopper ${j.track_id}`}>
            <li className="label-mono pb-1">
              #{j.track_id} · {j.customer_code ?? "walk-in shopper"}
            </li>
            {j.path.map((p, i) => {
              const done = p.t1 < now;
              const on = p.t0 <= now && now <= p.t1;
              return (
                <li key={i} className={`flex items-center justify-between gap-3 text-sm ${done ? "text-ink-soft" : ""}`}>
                  <span className="flex items-center gap-2">
                    <span aria-hidden className={`inline-block size-2.5 rounded-full ${on ? "bg-accent" : done ? "bg-foreground/40" : "border border-foreground/40"}`} />
                    <span className={on ? "font-semibold" : ""}>{name(p.camera)}</span>
                    {on && <span className="sr-only">(now)</span>}
                  </span>
                  <span className="meta">{hms(p.t0)}</span>
                </li>
              );
            })}
          </ol>
        </div>
      )}
    </section>
  );
}
