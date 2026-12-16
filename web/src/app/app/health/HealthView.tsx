"use client";

import { DatabaseIcon, PoseIcon, PulseIcon } from "@/components/icons";
import { AppHead, ErrorNote, LoadingNote } from "@/components/staff";
import { Button, InfoGrid, Input, Label, ProgressBar, StatusDot } from "@/components/ui";
import { ago, clock } from "@/lib/format";
import { usePoll, useSession } from "@/lib/session";
import { useState } from "react";

function Walkthrough() {
  const { backend, can, toast } = useSession();
  const w = usePoll((b) => (can("ADMIN") ? b.walkthroughs() : Promise.resolve(null)), [], 0);
  const [code, setCode] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  if (!w.data?.available || !backend) return null;
  return (
    <section aria-labelledby="walk" className="rounded-2xl border border-border bg-surface p-4">
      <h2 id="walk" className="label-mono">
        commissioning walk-through · simulated cameras
      </h2>
      <p className="mt-2 max-w-2xl text-sm text-ink-soft">
        Stage a scripted customer to check the whole chain: entry scan, camera, ST-GCN, alert, 10-second clip and the till hold. The
        alert arrives about 20 seconds later on the Live screen; scan the same pass code on a till to see the hold.
      </p>
      <div className="mt-3 max-w-xs">
        <Label htmlFor="wcode">Pass code (optional)</Label>
        <Input id="wcode" value={code} onChange={(e) => setCode(e.target.value)} placeholder="next free code" autoCapitalize="characters" />
      </div>
      <div className="mt-3 flex flex-wrap gap-2">
        {Object.entries(w.data.kinds).map(([k, label]) => (
          <Button
            key={k}
            variant={k === "conceal" ? "primary" : "secondary"}
            disabled={!!busy}
            onClick={async () => {
              setBusy(k);
              try {
                const r = await backend.runWalkthrough(k, code.trim());
                toast(`${r.customer_code} is walking in · action in ~${Math.round(r.action_at_s)} s on ${r.camera}`, "info");
              } catch (e) {
                toast((e as Error).message, "error");
              } finally {
                setBusy(null);
              }
            }}
          >
            {label}
          </Button>
        ))}
      </div>
    </section>
  );
}

export function HealthView() {
  const h = usePoll((b) => b.health(), [], 5000);
  const d = h.data;
  const usedPct = d ? ((d.storage.disk_total_gb - d.storage.disk_free_gb) / d.storage.disk_total_gb) * 100 : 0;

  return (
    <div className="space-y-6">
      <AppHead
        eyebrow="System health"
        title={
          <>
            Is everything <em>running</em>?
          </>
        }
        meta={d ? `server time ${clock(d.server_time)} · refreshed every 5 s` : "loading…"}
      />
      {h.error && <ErrorNote error={h.error} onRetry={h.reload} />}
      {h.loading && <LoadingNote text="checking services…" />}
      {d && (
        <>
          <div className="grid gap-3 md:grid-cols-3">
            {[
              { icon: DatabaseIcon, name: "Database", ok: d.database.ok, line: `${d.database.dialect} · ${d.database.latency_ms} ms` },
              { icon: PulseIcon, name: "Redis", ok: d.redis.ok, line: `${d.redis.mode} · ${d.redis.latency_ms ?? "n/a"} ms · ${d.redis.memory_mb ?? "n/a"} MB` },
              { icon: PoseIcon, name: "Live connections", ok: true, line: `${d.websocket_clients} dashboards connected` },
            ].map(({ icon: Icon, name, ok, line }) => (
              <div key={name} className="rounded-2xl border border-border bg-surface p-4">
                <div className="flex items-center justify-between">
                  <span className="grid size-10 place-items-center rounded-full bg-chip">
                    <Icon className="size-5" />
                  </span>
                  <span className="text-sm font-medium">
                    <StatusDot tone={ok ? "success" : "danger"} label={ok ? "ok" : "down"} pulse={!ok} />
                  </span>
                </div>
                <p className="display mt-3 text-2xl">{name}</p>
                <p className="meta">{line}</p>
              </div>
            ))}
          </div>

          <section aria-labelledby="edges" className="space-y-3">
            <h2 id="edges" className="label-mono">
              edge boxes
            </h2>
            {d.edge_nodes.length === 0 && <p className="text-sm text-ink-soft">No edge box has checked in yet.</p>}
            {d.edge_nodes.map((n) => (
              <div key={n.name} className="rounded-2xl border border-border bg-surface p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <p className="display text-2xl">
                    {n.name} <span className="meta">v{n.version}</span>
                  </p>
                  <span className="text-sm font-medium">
                    <StatusDot tone={n.online ? "success" : "danger"} label={n.online ? `online · heartbeat ${n.age_s}s ago` : "offline"} />
                  </span>
                </div>
                {n.stats && (
                  <InfoGrid
                    columns={4}
                    className="mt-3"
                    items={Object.entries(n.stats).map(([k, v]) => ({ label: k.replace("_", " "), value: k === "cpu" ? `${v}%` : String(v) }))}
                  />
                )}
              </div>
            ))}
          </section>

          <Walkthrough />

          <section aria-labelledby="storage" className="rounded-2xl border border-border bg-surface p-4">
            <h2 id="storage" className="label-mono">
              clip storage
            </h2>
            <p className="display mt-2 text-3xl">
              {d.storage.clips} clips · <em>{d.storage.clips_mb} MB</em>
            </p>
            <div className="mt-3">
              <ProgressBar value={usedPct} tone="ink" />
            </div>
            <p className="meta mt-2">
              {d.storage.disk_free_gb} GB free of {d.storage.disk_total_gb} GB · closed-incident clips are deleted after the retention period · checked {ago(d.server_time)}
            </p>
          </section>
        </>
      )}
    </div>
  );
}
