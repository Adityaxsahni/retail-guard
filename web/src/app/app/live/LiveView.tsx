"use client";

import Link from "next/link";

import { AppHead, CameraTile, ErrorNote, IncidentRow, LoadingNote, StatTile } from "@/components/staff";
import { Empty, StatusDot } from "@/components/ui";
import { clock, percent } from "@/lib/format";
import { usePoll, useSession } from "@/lib/session";

import { WatchBanner } from "../visitors/VisitorsView";

export function LiveView() {
  const { user, store, lang, can } = useSession();
  const sup = can("SUPERVISOR");
  const faces = usePoll((b) => (sup ? b.visitors({ watch: true }) : Promise.resolve(null)), [sup], 8000);
  const stats = usePoll((b) => b.stats(), [], 4000);
  const open = usePoll((b) => b.incidents({ status: ["OPEN", "ESCALATED"] }, lang), [lang], 4000);
  const tills = usePoll((b) => b.terminals(), [], 4000);
  const cams = usePoll((b) => b.cameras(), [], 6000);

  const held = tills.data?.filter((t) => t.lock) ?? [];
  const s = stats.data;
  const hour = Number(new Intl.DateTimeFormat("en-IN", { hour: "numeric", hour12: false, timeZone: "Asia/Kolkata" }).format(new Date()));
  const greet = hour < 12 ? "Good morning" : hour < 17 ? "Good afternoon" : "Good evening";

  return (
    <div className="space-y-8">
      <AppHead
        eyebrow={`Live · ${clock(new Date().toISOString())} · ${store?.name ?? "your store"}`}
        title={
          <>
            {greet}, <em>{user?.display_name.split(",")[0] ?? user?.username}</em>.
          </>
        }
        meta={
          open.data
            ? open.data.total
              ? `${open.data.total} incident${open.data.total === 1 ? "" : "s"} waiting for a person · ${held.length} till${held.length === 1 ? "" : "s"} on hold`
              : "nothing waiting for you right now"
            : "loading…"
        }
      />

      {stats.error && <ErrorNote error={stats.error} onRetry={stats.reload} />}
      {faces.data && faces.data.watch_seen.length > 0 && <WatchBanner seen={faces.data.watch_seen} />}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatTile label="waiting now" value={s?.open_now ?? "…"} note="open + escalated" tone={s?.open_now ? "accent" : undefined} pulse={!!s?.open_now} />
        <StatTile label="tills on hold" value={s?.active_locks ?? "…"} note="until a supervisor decides" tone={s?.active_locks ? "warning" : undefined} />
        <StatTile label="last 24 hours" value={s?.last_24h.total ?? "…"} note={s ? `${s.last_24h.CONCEALMENT} concealment · ${s.last_24h.DAMAGE} damage · ${s.last_24h.UNSCANNED} unscanned` : undefined} />
        <StatTile label="false alarms" value={s ? percent(s.false_positive_rate) : "…"} note="of resolved alerts" tone="success" />
      </div>

      {held.length > 0 && (
        <section aria-labelledby="held" className="space-y-3">
          <h2 id="held" className="label-mono">
            held checkouts
          </h2>
          <ul className="grid gap-3 md:grid-cols-2">
            {held.map((t) => (
              <li key={t.code}>
                <Link href="/app/pos/" className="card-lift grid-paper flex items-center justify-between gap-3 rounded-2xl border-[1.5px] border-foreground p-4">
                  <div>
                    <p className="label-mono !text-accent">
                      <StatusDot tone="danger" pulse label={`${t.code} · on hold`} />
                    </p>
                    <p className="display mt-1 text-3xl">{t.name}</p>
                    <p className="meta">
                      customer {t.lock?.customer_code} · since {clock(t.lock?.locked_at)}
                    </p>
                  </div>
                  <span className="shrink-0 whitespace-nowrap rounded-full bg-foreground px-4 py-1.5 text-sm font-medium text-background">Open POS</span>
                </Link>
              </li>
            ))}
          </ul>
        </section>
      )}

      <div className="grid gap-8 xl:grid-cols-[1.4fr_1fr] [&>*]:min-w-0">
        <section aria-labelledby="needs" className="space-y-3">
          <div className="flex items-baseline justify-between">
            <h2 id="needs" className="label-mono">
              needs a decision
            </h2>
            <Link href="/app/incidents/" className="text-sm font-semibold text-accent hover:underline">
              All incidents →
            </Link>
          </div>
          {open.error && <ErrorNote error={open.error} onRetry={open.reload} />}
          {open.loading && <LoadingNote text="loading alerts…" />}
          {open.data?.incidents.length === 0 && (
            <Empty title="All clear.">No open incidents. New alerts appear here within a few seconds.</Empty>
          )}
          <ul className="space-y-3">
            {open.data?.incidents.map((inc, i) => (
              <li key={inc.id}>
                <IncidentRow inc={inc} first={i === 0} />
              </li>
            ))}
          </ul>
        </section>

        <section aria-labelledby="cams" className="space-y-3">
          <div className="flex items-baseline justify-between">
            <h2 id="cams" className="label-mono">
              cameras · {s ? `${s.cameras_online} of ${s.cameras_total} online` : "…"}
            </h2>
            <Link href="/app/cameras/" className="text-sm font-semibold text-accent hover:underline">
              Details →
            </Link>
          </div>
          {cams.loading && <LoadingNote text="loading cameras…" />}
          <ul className="grid grid-cols-2 gap-3">
            {cams.data?.map((c) => (
              <li key={c.code}>
                <CameraTile c={c} compact />
              </li>
            ))}
          </ul>
        </section>
      </div>
    </div>
  );
}
