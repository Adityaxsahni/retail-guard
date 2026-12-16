"use client";

import { LayerToggles } from "@/components/LiveFrame";
import { AppHead, CameraTile, ErrorNote, LoadingNote } from "@/components/staff";
import { usePoll } from "@/lib/session";

export function CamerasView() {
  const cams = usePoll((b) => b.cameras(), [], 4000);
  const floors = [...new Set(cams.data?.map((c) => c.floor) ?? [])].sort();
  const online = cams.data?.filter((c) => c.status === "ONLINE").length ?? 0;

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
      {cams.error && <ErrorNote error={cams.error} onRetry={cams.reload} />}
      {cams.loading && <LoadingNote text="loading cameras…" />}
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
                  <CameraTile c={c} />
                </li>
              ))}
          </ul>
        </section>
      ))}
    </div>
  );
}
