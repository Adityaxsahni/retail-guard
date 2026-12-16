"use client";

import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { useState } from "react";

import { ArrowLeftIcon, SearchIcon } from "@/components/icons";
import { AppHead, ErrorNote, LoadingNote, StatTile } from "@/components/staff";
import { Alert, Button, Chip, Empty, InfoGrid, Input, Label, Spinner, Textarea } from "@/components/ui";
import { ago, BEHAVIOR_LABEL, dateTime } from "@/lib/format";
import { usePoll, useSession } from "@/lib/session";
import type { Visitor } from "@/lib/types";

/** Recognised visitors: pseudonymous codes, visit history, watchlist, erase on request. No pictures. */
export function VisitorsView() {
  const code = useSearchParams().get("code");
  const { can } = useSession();
  if (!can("SUPERVISOR")) {
    return (
      <div className="space-y-6">
        <AppHead eyebrow="Visitors" title={<>Recognised <em>visitors</em></>} />
        <Alert tone="info">Only a supervisor or admin can see recognised visitors.</Alert>
      </div>
    );
  }
  return code ? <VisitorDetailView code={code} /> : <VisitorListView />;
}

function VisitorListView() {
  const [q, setQ] = useState("");
  const [watchOnly, setWatchOnly] = useState(false);
  const list = usePoll((b) => b.visitors({ watch: watchOnly ? true : undefined, q: q.trim() || undefined }), [watchOnly, q], 6000);
  const d = list.data;

  return (
    <div className="space-y-6">
      <AppHead
        eyebrow="Visitors · face recognition"
        title={
          <>
            Who comes <em>back</em>.
          </>
        }
        meta={
          d
            ? d.enabled
              ? `recognition on · no face pictures kept, only encrypted embeddings · profiles deleted after ${d.retention_days} days without a visit`
              : "face recognition is off"
            : "loading…"
        }
      />
      {list.error && <ErrorNote error={list.error} onRetry={list.reload} />}
      {d && !d.enabled && (
        <Alert tone="info">
          Face recognition is off. An admin can turn it on in <Link href="/app/settings/" className="font-semibold underline">Settings</Link> after putting up the consent notice at the
          entrance. {d.total ? `${d.total} earlier profiles are kept until their retention ends or someone erases them.` : ""}
        </Alert>
      )}

      {d && d.watch_seen.length > 0 && <WatchBanner seen={d.watch_seen} />}

      <div className="grid grid-cols-3 gap-3">
        <StatTile label="visitors kept" value={d?.total ?? "…"} note="within retention" />
        <StatTile label="seen today" value={d?.seen_24h ?? "…"} note="last 24 hours" />
        <StatTile label="watchlist" value={d?.watchlist ?? "…"} note="staff-added, with a reason" tone={d?.watchlist ? "warning" : undefined} />
      </div>

      <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
        <label className="relative flex-1">
          <span className="sr-only">Search visitor or pass code</span>
          <SearchIcon className="pointer-events-none absolute left-3.5 top-1/2 size-4 -translate-y-1/2 text-muted" />
          <Input value={q} onChange={(e) => setQ(e.target.value)} placeholder="V-00012 or a pass code" className="pl-10" />
        </label>
        <div className="flex gap-2" role="group" aria-label="Filter">
          {[
            [false, "all"],
            [true, "watchlist"],
          ].map(([v, label]) => (
            <button
              key={String(label)}
              type="button"
              aria-pressed={watchOnly === v}
              onClick={() => setWatchOnly(v as boolean)}
              className={`rounded-full px-4 py-2 text-sm font-medium ${watchOnly === v ? "bg-foreground text-background" : "border border-foreground/20 text-ink-soft"}`}
            >
              {label as string}
            </button>
          ))}
        </div>
      </div>

      {list.loading && <LoadingNote text="loading visitors…" />}
      {d && d.visitors.length === 0 && <Empty title="Nobody yet.">{d.enabled ? "Visitors appear here a few seconds after a camera sees their face." : "Nothing recognised."}</Empty>}
      <ul className="space-y-2">
        {d?.visitors.map((v) => (
          <li key={v.visitor_code}>
            <VisitorRow v={v} />
          </li>
        ))}
      </ul>
    </div>
  );
}

export function WatchBanner({ seen }: { seen: { visitor_code: string; seen_at: string; reason: string | null; camera: string | null }[] }) {
  return (
    <section aria-label="Watchlisted visitors seen" className="rounded-2xl border-[1.5px] border-accent bg-surface p-4">
      <p className="label-mono !text-accent">watchlisted visitor in the store</p>
      <ul className="mt-2 space-y-1.5 text-sm">
        {seen.map((w) => (
          <li key={w.visitor_code} className="flex flex-wrap items-baseline gap-x-2">
            <Link href={`/app/visitors/?code=${encodeURIComponent(w.visitor_code)}`} className="font-mono font-semibold underline">
              {w.visitor_code}
            </Link>
            <span className="text-ink-soft">
              {w.camera ?? "a camera"} · {ago(w.seen_at)}
              {w.reason ? ` · "${w.reason}"` : ""}
            </span>
          </li>
        ))}
      </ul>
      <p className="meta mt-2">A face match can be wrong. Look first; don&apos;t act on the match alone.</p>
    </section>
  );
}

function VisitorRow({ v }: { v: Visitor }) {
  return (
    <Link
      href={`/app/visitors/?code=${encodeURIComponent(v.visitor_code)}`}
      className={`card-lift flex items-center justify-between gap-3 rounded-2xl bg-surface p-4 ${v.watch ? "border-[1.5px] border-accent" : "border border-border"}`}
    >
      <div className="min-w-0">
        <p className="flex flex-wrap items-center gap-2">
          <span className="font-mono text-base font-semibold">{v.visitor_code}</span>
          {v.watch && <Chip tone="accent">watchlist</Chip>}
          {v.customer_code && <Chip tone="tag">pass {v.customer_code}</Chip>}
        </p>
        <p className="meta mt-1">
          {v.visit_count} visit{v.visit_count === 1 ? "" : "s"} · last seen {ago(v.last_seen_at)} · first {dateTime(v.first_seen_at)}
        </p>
      </div>
      {v.incidents > 0 && <Chip tone="warning">{v.incidents} incident{v.incidents === 1 ? "" : "s"}</Chip>}
    </Link>
  );
}

function VisitorDetailView({ code }: { code: string }) {
  const { backend, toast, can } = useSession();
  const router = useRouter();
  const v = usePoll((b) => b.visitor(code), [code], 0);
  const [reason, setReason] = useState("");
  const [eraseReason, setEraseReason] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  async function run(fn: () => Promise<unknown>, done: string) {
    setBusy(true);
    setErr(null);
    try {
      await fn();
      toast(done);
      v.reload();
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const back = (
    <Link href="/app/visitors/" className="meta inline-flex items-center gap-2 hover:text-foreground">
      <ArrowLeftIcon className="size-4" /> all visitors
    </Link>
  );
  if (v.error && !v.data) return <div className="space-y-4">{back}<ErrorNote error={v.error} onRetry={v.reload} /></div>;
  if (!v.data) return <LoadingNote text="loading the visitor…" />;
  const d = v.data;

  return (
    <div className="space-y-6">
      {back}
      <AppHead
        eyebrow="Visitor · pseudonymous, no picture kept"
        title={
          <>
            <span className="font-mono">{d.visitor_code}</span> {d.watch ? <em>on the watchlist</em> : <em>recognised</em>}
          </>
        }
        meta={`first seen ${dateTime(d.first_seen_at)} · last seen ${ago(d.last_seen_at)} · viewing this page is logged`}
      />
      <div className="grid gap-6 lg:grid-cols-[1.2fr_1fr]">
        <div className="space-y-4">
          <InfoGrid
            items={[
              { label: "Visits", value: d.visit_count },
              { label: "Pass", value: d.customer_code ?? "not linked" },
              { label: "Incidents", value: d.incidents, tone: d.incidents ? "warning" : undefined },
              { label: "Model", value: d.model },
            ]}
          />
          <section aria-labelledby="seen" className="rounded-2xl border border-border bg-surface p-5">
            <h2 id="seen" className="label-mono">
              seen on cameras
            </h2>
            <ul className="mt-3 divide-y divide-border text-sm">
              {d.sightings.map((s, i) => (
                <li key={i} className="flex justify-between gap-3 py-2">
                  <span>{s.camera ?? "camera"}</span>
                  <span className="meta">
                    {dateTime(s.at)}
                    {s.similarity !== null ? ` · match ${s.similarity.toFixed(2)}` : " · first look"}
                  </span>
                </li>
              ))}
            </ul>
          </section>
          {d.incident_list.length > 0 && (
            <section aria-labelledby="incs" className="rounded-2xl border border-border bg-surface p-5">
              <h2 id="incs" className="label-mono">
                incidents
              </h2>
              <ul className="mt-3 space-y-2 text-sm">
                {d.incident_list.map((i) => (
                  <li key={i.id}>
                    <Link href={`/app/incident/?id=${i.id}`} className="flex justify-between gap-3 hover:underline">
                      <span>
                        #{i.id} · {BEHAVIOR_LABEL[i.behavior_type]}
                      </span>
                      <span className="meta">
                        {i.status.toLowerCase()}
                        {i.resolution ? `, ${i.resolution.toLowerCase().replace("_", " ")}` : ""} · {dateTime(i.event_at)}
                      </span>
                    </Link>
                  </li>
                ))}
              </ul>
            </section>
          )}
        </div>

        <div className="space-y-4">
          <section aria-labelledby="watch" className={`rounded-2xl bg-surface p-5 ${d.watch ? "border-[1.5px] border-accent" : "border border-border"}`}>
            <p className="eyebrow">Watchlist</p>
            <h2 id="watch" className="display mt-1 text-3xl">
              {d.watch ? (
                <>
                  Staff are <em>told</em>.
                </>
              ) : (
                <>
                  Not <em>watched</em>.
                </>
              )}
            </h2>
            {d.watch ? (
              <>
                <p className="mt-2 text-sm text-ink-soft">
                  Added by {d.watch_by ?? "staff"} {d.watch_at ? ago(d.watch_at) : ""}: &ldquo;{d.watch_reason}&rdquo;. When this visitor comes in, staff see a notice. Nothing is held or blocked.
                </p>
                <Button variant="secondary" className="mt-4" disabled={busy} onClick={() => backend && run(() => backend.watchVisitor(code, false, "removed"), "Removed from the watchlist")}>
                  Remove from watchlist
                </Button>
              </>
            ) : (
              <>
                <p className="mt-2 text-sm text-ink-soft">Only after a confirmed incident. Say why; it is kept in the audit log with your name.</p>
                <div className="mt-3">
                  <Label htmlFor="why">Reason</Label>
                </div>
                <Textarea id="why" value={reason} onChange={(e) => setReason(e.target.value)} placeholder="e.g. incident #42 confirmed on clip, item surrendered" />
                <Button className="mt-3" disabled={busy || reason.trim().length < 3} onClick={() => backend && run(() => backend.watchVisitor(code, true, reason), "Added to the watchlist")}>
                  {busy && <Spinner />} Add to watchlist
                </Button>
              </>
            )}
          </section>

          {can("SUPERVISOR") && (
            <section aria-labelledby="erase" className="rounded-2xl border border-border bg-surface p-5">
              <p className="eyebrow">Right to erasure</p>
              <h2 id="erase" className="display mt-1 text-2xl">
                Delete this <em>profile</em>
              </h2>
              <p className="mt-2 text-sm text-ink-soft">When the person asks (DPDP Act 2023). Deletes the face embedding and sightings now. Incidents stay, without the link.</p>
              <div className="mt-3">
                <Label htmlFor="ewhy">Reason</Label>
              </div>
              <Input id="ewhy" value={eraseReason} onChange={(e) => setEraseReason(e.target.value)} placeholder="customer asked at the counter" />
              <Button
                variant="danger"
                className="mt-3"
                disabled={busy || eraseReason.trim().length < 3}
                onClick={() =>
                  backend &&
                  run(async () => {
                    await backend.eraseVisitor(code, eraseReason);
                    router.push("/app/visitors/");
                  }, `${code} erased`)
                }
              >
                Erase {code}
              </Button>
            </section>
          )}
          {err && <Alert>{err}</Alert>}
        </div>
      </div>
    </div>
  );
}
