"use client";

import { useState } from "react";

import { FollowCustomer } from "@/components/FollowCustomer";
import { LayerToggles, LiveFrame } from "@/components/LiveFrame";
import { ANGLES, type Angle } from "@/lib/sim3d/world-angles";
import { AppHead, CameraTile, ErrorNote, LoadingNote } from "@/components/staff";
import { usePoll } from "@/lib/session";

export function CamerasView() {
  const cams = usePoll((b) => b.cameras(), [], 4000);
  const floors = [...new Set(cams.data?.map((c) => c.floor) ?? [])].sort();
  const online = cams.data?.filter((c) => c.status === "ONLINE").length ?? 0;
  const [focus, setFocus] = useState<string | null>(null);
  const [angle, setAngle] = useState<Angle>("front");
  const big = cams.data?.find((c) => c.code === focus);

  return (
    <div className="space-y-6">
      <AppHead
        eyebrow="Cameras"
        title={
          <>
            Every aisle, <em>at a</em> glance.
          </>
        }
        meta={cams.data ? `${online} of ${cams.data.length} online · heads blurred at the camera · people, products and bags outlined live` : "loading…"}
      />
      <LayerToggles />
      {big && (
        <section aria-label={`${big.name}, large view`} className="overflow-hidden rounded-2xl border border-border bg-surface">
          <LiveFrame key={big.code} code={big.code} alt={`Live view of ${big.name}`} className="aspect-video w-full" showFps angle={angle} />
          <div className="flex flex-wrap items-center justify-between gap-3 p-3.5">
            <p className="display truncate text-xl leading-tight">{big.name}</p>
            <span className="flex flex-wrap gap-1.5" role="group" aria-label="Camera angle">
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
            </span>
            <button type="button" onClick={() => setFocus(null)} className="rounded-full border border-foreground/20 px-3 py-1 text-xs font-medium hover:bg-foreground hover:text-background">
              Close
            </button>
          </div>
        </section>
      )}
      {cams.error && <ErrorNote error={cams.error} onRetry={cams.reload} />}
      {cams.loading && <LoadingNote text="loading cameras…" />}
      {cams.data && <FollowCustomer cams={cams.data} />}
      {floors.map((f) => (
        <section key={f} aria-labelledby={`floor-${f}`} className="space-y-3">
          <h2 id={`floor-${f}`} className="label-mono">
            {f === "G" ? "ground floor" : `floor ${f}`}
          </h2>
          <ul className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {cams.data
              ?.filter((c) => c.floor === f)
              .map((c) => (
                <li key={c.code}>
                  <CameraTile c={c} onWatch={() => setFocus(c.code)} />
                </li>
              ))}
          </ul>
        </section>
      ))}
    </div>
  );
}
