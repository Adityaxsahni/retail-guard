"use client";

import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { useState } from "react";

import { ArrowLeftIcon, CheckIcon } from "@/components/icons";
import { ClipPlayer, ConfirmDialog, ErrorNote, LangSwitch, LoadingNote, SeverityChip, StatusChip } from "@/components/staff";
import { Alert, Button, Chip, InfoGrid } from "@/components/ui";
import { ACTION_COPY, BEHAVIOR_LABEL, confidenceWord, dateTime, missingFromBill, RESOLUTION_LABEL, rupees, where } from "@/lib/format";
import { usePoll, useSession } from "@/lib/session";
import type { ResolveAction } from "@/lib/types";

const ACTIONS: { a: ResolveAction; variant: "accent" | "primary" | "secondary" | "danger" }[] = [
  { a: "clear", variant: "primary" },
  { a: "surrendered", variant: "secondary" },
  { a: "paid", variant: "secondary" },
  { a: "escalate", variant: "danger" },
];

const CART_TONE: Record<string, { label: string; tone: "success" | "danger" | "tag" | "warning" }> = {
  IN_CART: { label: "in cart", tone: "tag" },
  MISSING: { label: "not scanned", tone: "danger" },
  BILLED: { label: "billed", tone: "success" },
  RETURNED: { label: "returned", tone: "tag" },
};

export function IncidentView() {
  const id = Number(useSearchParams().get("id"));
  const { lang, can, backend, toast, bump, user } = useSession();
  const [pending, setPending] = useState<ResolveAction | null>(null);
  const inc = usePoll((b) => b.incident(id, lang), [id, lang], 5000);

  if (!id) return <Alert>No incident chosen.</Alert>;
  if (inc.error && !inc.data) return <ErrorNote error={inc.error} onRetry={inc.reload} />;
  if (!inc.data) return <LoadingNote text="loading the incident…" />;

  const d = inc.data;
  const decided = d.status === "RESOLVED";
  const missing = missingFromBill(d.cart ?? []);
  const activeLocks = (d.locks ?? []).filter((l) => l.is_locked);
  const text = d.texts?.[lang] ?? d.text;

  return (
    <div className="space-y-6">
      <Link href="/app/incidents/" className="meta inline-flex items-center gap-2 hover:text-foreground">
        <ArrowLeftIcon className="size-4" /> all incidents
      </Link>

      <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <p className="eyebrow">
            Incident #{d.id} · {dateTime(d.event_at)}
          </p>
          <h1 className="display mt-2 text-4xl sm:text-5xl">
            {BEHAVIOR_LABEL[d.behavior_type].split(" ")[0]} <em>{BEHAVIOR_LABEL[d.behavior_type].split(" ").slice(1).join(" ")}</em>
          </h1>
          <div className="mt-3 flex flex-wrap gap-2">
            <StatusChip inc={d} />
            <SeverityChip s={d.severity} />
            {activeLocks.map((l) => (
              <Chip key={l.id} tone="warning">
                {l.terminal} on hold
              </Chip>
            ))}
          </div>
        </div>
        <LangSwitch />
      </div>

      <div className="grid gap-6 lg:grid-cols-[1.25fr_1fr]">
        <div className="space-y-4">
          <ClipPlayer inc={d} />
          <blockquote lang={lang === "hi" ? "hi" : undefined} className="rounded-2xl border border-border bg-surface-2 p-4 text-[0.9375rem] leading-relaxed text-ink-soft">
            {text}
          </blockquote>
          <InfoGrid
            items={[
              { label: "Customer", value: d.customer_code ?? `Track ${d.track_id}, not linked` },
              { label: "Where", value: where(d.camera) },
              { label: "Confidence", value: confidenceWord(d.confidence), tone: d.confidence >= 0.85 ? "accent" : undefined },
              {
                label: "Visitor",
                value: d.visitor_code ? (
                  <Link href={`/app/visitors/?code=${encodeURIComponent(d.visitor_code)}`} className="font-mono underline">
                    {d.visitor_code}
                    {d.visitor ? ` · ${d.visitor.visit_count} visit${d.visitor.visit_count === 1 ? "" : "s"}${d.visitor.watch ? " · watchlist" : ""}` : ""}
                  </Link>
                ) : (
                  "not recognised"
                ),
                tone: d.visitor?.watch ? "accent" : undefined,
              },
              { label: "Model", value: d.model_name ?? "n/a" },
              { label: "Camera", value: d.camera?.name ?? "n/a" },
              { label: "Status", value: decided ? `Resolved, ${d.resolution ? RESOLUTION_LABEL[d.resolution].toLowerCase() : ""}` : d.status === "ESCALATED" ? "Escalated, hold kept" : "Waiting for a person", dot: !decided },
            ]}
          />
        </div>

        <div className="space-y-4">
          {/* Decision card */}
          <section aria-labelledby="decide" className={`rounded-2xl bg-surface p-5 ${decided ? "border border-border" : "border-[1.5px] border-foreground"}`}>
            <p className="eyebrow">Staff decision</p>
            <h2 id="decide" className="display mt-1 text-3xl">
              {decided ? (
                <>
                  Decided<em>.</em>
                </>
              ) : (
                <>
                  What did the clip <em>show</em>?
                </>
              )}
            </h2>
            {decided ? (
              <div className="mt-3 flex items-start gap-3 rounded-xl bg-success-soft p-3 text-sm text-success">
                <CheckIcon className="mt-0.5 size-4 shrink-0" />
                <span>
                  {d.resolution ? RESOLUTION_LABEL[d.resolution] : "Resolved"} at {dateTime(d.resolved_at)}
                  {d.resolution_note ? `: "${d.resolution_note}"` : ""}
                </span>
              </div>
            ) : can("SUPERVISOR") ? (
              <>
                <p className="mt-2 text-sm text-ink-soft">Watch the clip first. Your choice is final and logged with your name.</p>
                <div className="mt-4 grid gap-2 sm:grid-cols-2">
                  {ACTIONS.filter(({ a }) => !(a === "escalate" && d.status === "ESCALATED")).map(({ a, variant }) => (
                    <Button key={a} variant={variant} onClick={() => setPending(a)} className="w-full">
                      {ACTION_COPY[a].label}
                    </Button>
                  ))}
                </div>
              </>
            ) : (
              <div className="mt-3">
                <Alert tone="info">Signed in as {user?.role.toLowerCase()}. Only a supervisor can decide. They have been notified.</Alert>
              </div>
            )}
          </section>

          {/* Cart vs bill */}
          <section aria-labelledby="cart" className="rounded-2xl border border-border bg-surface p-5">
            <div className="flex items-baseline justify-between">
              <h2 id="cart" className="label-mono">
                virtual cart vs bill
              </h2>
              {(d.cart ?? []).some((c) => c.status === "MISSING") ? <Chip tone="danger">{(d.cart ?? []).filter((c) => c.status === "MISSING").length} not scanned</Chip> : missing.length > 0 ? <Chip tone="tag">{missing.length} not billed yet</Chip> : null}
            </div>
            {(d.cart ?? []).length === 0 ? (
              <p className="mt-3 text-sm text-ink-soft">{d.customer_code ? "No items recorded for this pass yet." : "Not linked to a pass, so there is no cart."}</p>
            ) : (
              <ul className="mt-3 divide-y divide-border">
                {d.cart!.map((c) => (
                  <li key={c.id} className="flex items-center justify-between gap-3 py-2.5">
                    <div className="min-w-0">
                      <p className={`truncate text-sm ${c.incident_id === d.id ? "font-semibold" : "text-ink-soft"}`}>
                        {c.item_name} {c.qty > 1 && <span className="meta">× {c.qty}</span>}
                      </p>
                      <p className="meta">{rupees(c.price)}{c.incident_id === d.id ? " · linked to this alert" : ""}</p>
                    </div>
                    <Chip tone={CART_TONE[c.status]?.tone ?? "tag"}>{CART_TONE[c.status]?.label ?? c.status.toLowerCase()}</Chip>
                  </li>
                ))}
              </ul>
            )}
          </section>

          {/* Audit trail */}
          <section aria-labelledby="audit" className="rounded-2xl border border-border bg-surface p-5">
            <h2 id="audit" className="label-mono">
              audit trail
            </h2>
            <ol className="mt-3 space-y-3">
              {(d.audit ?? []).map((a, i) => (
                <li key={i} className="flex gap-3">
                  <span aria-hidden className={`mt-1.5 size-2 shrink-0 rounded-full ${i === (d.audit?.length ?? 0) - 1 ? "bg-accent" : "bg-faint"}`} />
                  <div>
                    <p className="text-sm">
                      <span className="font-semibold">{a.actor}</span> <span className="text-ink-soft">{a.action.replace(/[._]/g, " ")}</span>
                    </p>
                    <p className="meta">
                      {dateTime(a.at)}
                      {a.details && "note" in a.details && a.details.note ? ` · "${String(a.details.note)}"` : ""}
                      {a.details && "reason" in a.details && a.details.reason ? ` · "${String(a.details.reason)}"` : ""}
                    </p>
                  </div>
                </li>
              ))}
            </ol>
          </section>
        </div>
      </div>

      {pending && (
        <ConfirmDialog
          open
          title={ACTION_COPY[pending].label}
          body={ACTION_COPY[pending].confirm}
          confirmLabel="Confirm"
          tone={pending === "escalate" ? "danger" : "primary"}
          noteLabel="Note for the record"
          onClose={() => setPending(null)}
          onConfirm={async (note) => {
            const r = await backend!.resolve(d.id, pending, note);
            toast(`${ACTION_COPY[pending].done}${r.released_locks ? ` · ${r.released_locks} till released` : ""}`);
            bump();
          }}
        />
      )}
    </div>
  );
}
