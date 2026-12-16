"use client";

import Link from "next/link";
import { type ReactNode, useCallback, useEffect, useRef, useState } from "react";

import { ago, BEHAVIOR_LABEL, clock, confidenceWord, RESOLUTION_LABEL, STATUS_LABEL, where } from "@/lib/format";
import { useSession } from "@/lib/session";
import type { ReplayFeed } from "@/lib/sim3d/feed";
import type { AlertLang, Camera, Incident, Terminal } from "@/lib/types";

import { Camera3D, LiveFrame } from "./LiveFrame";
import { ArrowRightIcon, CctvIcon, LockIcon, SkeletonFigure, UnlockIcon } from "./icons";
import { Alert, Button, Chip, HatchTile, Input, Label, Spinner, StatusDot, Textarea } from "./ui";

/** Heading for an app screen: eyebrow, serif title with an italic word, meta line, actions. */
export function AppHead({ eyebrow, title, meta, actions }: { eyebrow: string; title: ReactNode; meta?: ReactNode; actions?: ReactNode }) {
  return (
    <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
      <div>
        <p className="eyebrow">{eyebrow}</p>
        <h1 className="display mt-2 text-4xl sm:text-5xl">{title}</h1>
        {meta && <p className="meta mt-2">{meta}</p>}
      </div>
      {actions && <div className="flex flex-wrap gap-2">{actions}</div>}
    </div>
  );
}

export function StatTile({ label, value, note, tone, pulse }: { label: string; value: ReactNode; note?: string; tone?: "accent" | "success" | "warning"; pulse?: boolean }) {
  const color = tone === "accent" ? "text-accent" : tone === "success" ? "text-success" : tone === "warning" ? "text-warning" : "";
  return (
    <div className={`rounded-2xl bg-surface p-4 ${pulse ? "border-[1.5px] border-foreground" : "border border-border"}`}>
      <p className="label-mono flex items-center gap-1.5">
        {pulse && <span aria-hidden className="live-dot size-1.5 rounded-full bg-accent" />}
        {label}
      </p>
      <p className={`display mt-1 text-4xl leading-none ${color}`}>{value}</p>
      {note && <p className="meta mt-1.5">{note}</p>}
    </div>
  );
}

export function StatusChip({ inc }: { inc: Pick<Incident, "status" | "resolution"> }) {
  if (inc.status === "OPEN") return <Chip tone="danger">open</Chip>;
  if (inc.status === "ESCALATED") return <Chip tone="warning">escalated</Chip>;
  return <Chip tone="success">{inc.resolution ? RESOLUTION_LABEL[inc.resolution].toLowerCase() : "resolved"}</Chip>;
}

export function SeverityChip({ s }: { s: Incident["severity"] }) {
  return s === "HIGH" ? <Chip tone="accent">high</Chip> : s === "MEDIUM" ? <Chip tone="tag">medium</Chip> : <Chip>low</Chip>;
}

/** One incident in a list: a card like NoteMind's course cards, hatch on the left. */
export function IncidentRow({ inc, first = false }: { inc: Incident; first?: boolean }) {
  const needs = inc.status !== "RESOLVED";
  return (
    <Link
      href={`/app/incident/?id=${inc.id}`}
      className={`card-lift group flex w-full min-w-0 gap-3 overflow-hidden rounded-2xl bg-surface p-3 sm:gap-4 ${first ? "border-[1.5px] border-foreground" : "border border-border"}`}
    >
      <HatchTile className="grid w-20 shrink-0 place-items-center rounded-xl sm:w-24">
        <SkeletonFigure reach={inc.behavior_type === "CONCEALMENT"} className="h-16 w-14" />
      </HatchTile>
      <div className="min-w-0 flex-1 py-0.5">
        <div className="flex flex-wrap items-center gap-1.5">
          <StatusChip inc={inc} />
          <SeverityChip s={inc.severity} />
        </div>
        <p className="display mt-1.5 truncate text-2xl leading-tight">{BEHAVIOR_LABEL[inc.behavior_type]}</p>
        <p className="meta truncate">
          {inc.customer_code ?? `track ${inc.track_id}`} · {where(inc.camera).toLowerCase()} · {clock(inc.event_at)} · {ago(inc.event_at)}
        </p>
      </div>
      <span
        className={`hidden shrink-0 self-center rounded-full px-4 py-1.5 text-sm font-medium transition sm:inline-flex ${
          needs ? "bg-accent text-accent-foreground group-hover:bg-accent/90" : "border border-foreground/25"
        }`}
      >
        {needs ? "Review" : "Open"}
      </span>
      <ArrowRightIcon aria-hidden className="size-5 shrink-0 self-center text-muted sm:hidden" />
    </Link>
  );
}

/** Modal confirm with an optional note field. Says exactly what will happen. */
function ConfirmBody({
  title,
  body,
  confirmLabel,
  tone = "primary",
  noteLabel,
  noteRequired = false,
  onConfirm,
  onClose,
}: {
  title: string;
  body: string;
  confirmLabel: string;
  tone?: "primary" | "accent" | "danger";
  noteLabel?: string;
  noteRequired?: boolean;
  onConfirm: (note: string) => Promise<void>;
  onClose: () => void;
}) {
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    ref.current?.querySelector<HTMLElement>("textarea, button")?.focus();
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const tooShort = noteRequired && note.trim().length < 3;
  return (
    <div className="fixed inset-0 z-50 flex items-end justify-center bg-foreground/40 p-0 sm:items-center sm:p-6" onClick={onClose}>
      <div
        ref={ref}
        role="dialog"
        aria-modal="true"
        aria-labelledby="confirm-title"
        onClick={(e) => e.stopPropagation()}
        className="animate-rise safe-bottom w-full max-w-md rounded-t-3xl border border-border bg-surface p-6 shadow-card-lg sm:rounded-3xl"
      >
        <p className="eyebrow">Confirm</p>
        <h2 id="confirm-title" className="display mt-2 text-3xl">
          {title}
        </h2>
        <p className="mt-2 text-sm leading-relaxed text-ink-soft">{body}</p>
        {noteLabel && (
          <div className="mt-4">
            <Label htmlFor="confirm-note">{noteLabel}</Label>
            <Textarea id="confirm-note" value={note} onChange={(e) => setNote(e.target.value)} maxLength={300} placeholder={noteRequired ? "Required, 3 letters or more" : "Optional"} />
          </div>
        )}
        {err && (
          <div className="mt-3">
            <Alert>{err}</Alert>
          </div>
        )}
        <div className="mt-5 flex flex-col-reverse gap-2 sm:flex-row sm:justify-end">
          <Button variant="secondary" onClick={onClose}>
            Cancel
          </Button>
          <Button
            variant={tone === "danger" ? "danger" : tone}
            disabled={busy || tooShort}
            onClick={async () => {
              setBusy(true);
              setErr(null);
              try {
                await onConfirm(note.trim());
                onClose();
              } catch (e) {
                setErr((e as Error).message);
              } finally {
                setBusy(false);
              }
            }}
          >
            {busy && <Spinner />}
            {confirmLabel}
          </Button>
        </div>
      </div>
    </div>
  );
}

type ConfirmProps = Parameters<typeof ConfirmBody>[0] & { open: boolean };

export function ConfirmDialog({ open, ...rest }: ConfirmProps) {
  // Mounted only while open, so the note and error start empty every time.
  return open ? <ConfirmBody {...rest} /> : null;
}

/**
 * The moment of the alert re-drawn in 3D from the simulated camera's motion (kept 30 minutes on the server),
 * looped, with the incident's person outlined. Renders nothing for real cameras or older alerts.
 */
function Replay3D({ inc, onReady }: { inc: Incident; onReady: (ok: boolean) => void }) {
  const { backend } = useSession();
  const [feed, setFeed] = useState<ReplayFeed | null>(null);
  const code = inc.camera?.code;
  useEffect(() => {
    if (!backend?.motion || !code) return onReady(false);
    let alive = true;
    const t = Date.parse(inc.event_at) / 1000;
    const pre = inc.clip?.pre_event_s ?? 5;
    const post = inc.clip?.post_event_s ?? 5;
    import("@/lib/sim3d/feed")
      .then(async ({ ReplayFeed }) => {
        const f = new ReplayFeed(t - pre, t + post);
        f.focus = inc.track_id ?? null;
        const ok = await f.load(code, backend.motion!.bind(backend));
        if (!alive) return;
        if (ok) setFeed(f);
        onReady(ok);
      })
      .catch(() => alive && onReady(false));
    return () => {
      alive = false;
    };
  }, [backend, code, inc.event_at, inc.track_id, inc.clip?.pre_event_s, inc.clip?.post_event_s, onReady]);
  if (!feed || !code) return null;
  return (
    <div className="relative aspect-video w-full bg-black">
      <Camera3D feed={feed} code={code} badge="3D REPLAY" />
    </div>
  );
}

/** The 10-second clip (or its 3D replay on a simulated camera), or a hatched tile that says why there is none. */
export function ClipPlayer({ inc }: { inc: Incident }) {
  const { backend } = useSession();
  const url = backend?.clipUrl(inc) ?? null;
  const [has3d, setHas3d] = useState(false);
  const [view, setView] = useState<"3d" | "clip">("3d");
  const onReady = useCallback((ok: boolean) => setHas3d(ok), []);
  if (!url) {
    return (
      <HatchTile caption={inc.behavior_type === "UNSCANNED" ? "found at billing · no clip" : "clip not uploaded yet"} className="grid aspect-video place-items-center rounded-2xl">
        <CctvIcon className="size-10 text-muted" />
      </HatchTile>
    );
  }
  return (
    <figure className="overflow-hidden rounded-2xl border border-border bg-foreground">
      <div className={has3d && view === "3d" ? "" : "hidden"}>
        <Replay3D inc={inc} onReady={onReady} />
      </div>
      {!(has3d && view === "3d") && (
        <video src={url} controls playsInline preload="metadata" className="aspect-video w-full bg-foreground" aria-label="10-second evidence clip, heads blurred" />
      )}
      <figcaption className="flex flex-wrap items-center justify-between gap-2 bg-surface px-3 py-2">
        {has3d && (
          <span className="flex gap-1" role="group" aria-label="Evidence view">
            {(
              [
                ["3d", "3D replay"],
                ["clip", "recorded clip"],
              ] as const
            ).map(([k, label]) => (
              <button
                key={k}
                type="button"
                aria-pressed={view === k}
                onClick={() => setView(k)}
                className={`rounded-full px-3 py-1 text-xs font-medium ${view === k ? "bg-foreground text-background" : "border border-foreground/20"}`}
              >
                {label}
              </button>
            ))}
          </span>
        )}
        <span className="meta">
          {inc.clip?.duration_s ?? 10} s · {inc.clip?.pre_event_s ?? 5} s before, {inc.clip?.post_event_s ?? 5} s after · heads blurred
        </span>
        <Chip tone="tag">sha-256 {inc.clip?.sha256?.slice(0, 8)}</Chip>
      </figcaption>
    </figure>
  );
}

export function LangSwitch() {
  const { lang, setLang } = useSession();
  const opts: [AlertLang, string][] = [
    ["en", "English"],
    ["hi", "हिंदी"],
    ["hinglish", "Hinglish"],
  ];
  return (
    <div role="radiogroup" aria-label="Alert language" className="inline-flex rounded-full border border-foreground/20 bg-surface p-0.5">
      {opts.map(([v, label]) => (
        <button
          key={v}
          type="button"
          role="radio"
          aria-checked={lang === v}
          onClick={() => setLang(v)}
          className={`min-h-9 rounded-full px-3.5 text-xs font-medium transition ${lang === v ? "bg-foreground text-background" : "text-ink-soft hover:text-foreground"}`}
        >
          {label}
        </button>
      ))}
    </div>
  );
}

/** One till: state, who is at it, the hold, and what this role can do about it. */
export function TerminalCard({ t, onChanged }: { t: Terminal; onChanged: () => void }) {
  const { backend, can, toast, bump } = useSession();
  const [overrideOpen, setOverrideOpen] = useState(false);
  const [lockOpen, setLockOpen] = useState(false);
  const [code, setCode] = useState("");
  const [checking, setChecking] = useState(false);
  const [result, setResult] = useState<{ tone: "success" | "error" | "warning"; text: string } | null>(null);
  const locked = !!t.lock;

  async function check() {
    if (!backend || code.trim().length < 2) return;
    setChecking(true);
    setResult(null);
    try {
      const r = await backend.checkFlag(t.code, code);
      if (r.locked) setResult({ tone: "error", text: `On hold: ${r.flag?.reason ?? "another customer's hold is still open"}. A supervisor has been notified.` });
      else if (r.status === "OVERRIDDEN") setResult({ tone: "warning", text: "Overridden by a supervisor in the last 15 minutes. Billing can continue." });
      else setResult({ tone: "success", text: `No open alerts${r.latency_ms !== undefined ? ` (${r.latency_ms} ms)` : ""}. Billing can continue.` });
      onChanged();
      bump();
    } catch (e) {
      setResult({ tone: "error", text: (e as Error).message });
    } finally {
      setChecking(false);
    }
  }

  return (
    <article className={`overflow-hidden rounded-2xl bg-surface ${locked ? "border-[1.5px] border-foreground" : "border border-border"}`}>
      <div className={`flex items-center justify-between gap-3 px-5 py-4 ${locked ? "grid-paper" : ""}`}>
        <div>
          <p className="label-mono">{t.code}</p>
          <h3 className="display text-3xl">{t.name}</h3>
        </div>
        <span className={`grid size-12 place-items-center rounded-2xl shadow-card ${locked ? "bg-foreground text-background" : "bg-background"}`}>
          {locked ? <LockIcon className="size-6" /> : <UnlockIcon className="size-6" />}
        </span>
      </div>
      <div className="space-y-4 p-5 pt-3">
        <dl className="grid grid-cols-2 overflow-hidden rounded-2xl border border-border">
          <div className="p-3">
            <dt className="label-mono">state</dt>
            <dd className="mt-1 text-sm font-semibold">
              <StatusDot tone={locked ? "danger" : t.state === "SCANNING" ? "success" : "muted"} pulse={locked} label={locked ? "On hold" : t.state === "SCANNING" ? "Billing" : "Idle"} />
            </dd>
          </div>
          <div className="border-l border-border p-3">
            <dt className="label-mono">customer</dt>
            <dd className="mt-1 text-sm font-semibold">{t.customer_code ?? "none"}</dd>
          </div>
          <div className="col-span-2 border-t border-border bg-surface-2 p-3">
            <dt className="label-mono">{locked ? "hold reason" : "last seen"}</dt>
            <dd className="mt-1 text-sm">{locked ? `${t.lock?.lock_reason} · since ${clock(t.lock?.locked_at)}` : ago(t.last_seen_at)}</dd>
          </div>
        </dl>

        {locked && (
          <div className="flex flex-wrap gap-2">
            {t.lock?.incident_id && (
              <Link href={`/app/incident/?id=${t.lock.incident_id}`} className="inline-flex min-h-11 items-center gap-2 rounded-full bg-accent px-5 text-sm font-medium text-accent-foreground hover:bg-accent/90">
                Review the clip <ArrowRightIcon className="size-4" />
              </Link>
            )}
            {can("SUPERVISOR") && (
              <Button variant="secondary" onClick={() => setOverrideOpen(true)}>
                Override hold
              </Button>
            )}
          </div>
        )}
        {!locked && can("SUPERVISOR") && (
          <Button variant="ghost" className="!px-0" onClick={() => setLockOpen(true)}>
            Put a manual hold on this till
          </Button>
        )}

        <form
          onSubmit={(e) => {
            e.preventDefault();
            check();
          }}
          className="border-t border-border pt-4"
        >
          <Label htmlFor={`pass-${t.code}`}>Scan or type a pass code</Label>
          <div className="flex gap-2">
            <Input id={`pass-${t.code}`} value={code} onChange={(e) => setCode(e.target.value)} placeholder="e.g. C-1011" autoCapitalize="characters" />
            <Button type="submit" disabled={checking || code.trim().length < 2} className="shrink-0">
              {checking && <Spinner />}
              Check
            </Button>
          </div>
          {result && (
            <div className="mt-3">
              <Alert tone={result.tone}>{result.text}</Alert>
            </div>
          )}
        </form>
      </div>

      <ConfirmDialog
        open={overrideOpen}
        title={`Release ${t.name}?`}
        body="Billing continues for this customer. The incident stays open for review, and re-scans of the same pass on this till pass for 15 minutes. Your name and reason are logged."
        confirmLabel="Release hold"
        tone="accent"
        noteLabel="Reason"
        noteRequired
        onClose={() => setOverrideOpen(false)}
        onConfirm={async (reason) => {
          await backend!.override(t.code, reason);
          toast(`${t.name} released`);
          onChanged();
          bump();
        }}
      />
      <ConfirmDialog
        open={lockOpen}
        title={`Hold ${t.name}?`}
        body="Billing on this till waits until a supervisor releases it. Use this only when you have seen something yourself."
        confirmLabel="Put on hold"
        tone="danger"
        noteLabel="What did you see?"
        noteRequired
        onClose={() => setLockOpen(false)}
        onConfirm={async (reason) => {
          await backend!.manualLock(t.code, reason);
          toast(`${t.name} on hold`, "info");
          onChanged();
          bump();
        }}
      />
    </article>
  );
}

export function CameraTile({ c, compact = false, onWatch }: { c: Camera; compact?: boolean; onWatch?: () => void }) {
  const { backend } = useSession();
  const live = !!backend && c.status !== "OFFLINE";
  const tone = c.status === "ONLINE" ? "success" : c.status === "DEGRADED" ? "warning" : "danger";
  return (
    <article className="overflow-hidden rounded-2xl border border-border bg-surface">
      <div className="relative">
        {live ? (
          <LiveFrame
            code={c.code}
            alt={`Live frame from ${c.name}, heads blurred, with detected people, products and bags outlined`}
            className={compact ? "h-24" : "h-44"}
            every={compact ? 2000 : 900}
            compact={compact}
          />
        ) : (
          <HatchTile caption={`${c.code.toLowerCase()} · heads blurred`} className={`grid place-items-center ${compact ? "h-24" : "h-36"}`}>
            <CctvIcon className="size-8 text-muted" />
          </HatchTile>
        )}
        <span className="absolute right-2 top-2 rounded-full bg-background/95 px-2.5 py-1 text-[0.6875rem] font-medium">
          <StatusDot tone={tone} label={c.status.toLowerCase()} pulse={c.status !== "ONLINE"} />
        </span>
        {c.is_entry && <Chip tone="accent" className="absolute left-2 top-2">entry</Chip>}
      </div>
      <div className="p-3.5">
        <div className="flex items-start justify-between gap-2">
          <div className="min-w-0">
            <p className="display truncate text-xl leading-tight">{c.name}</p>
            <p className="meta">floor {c.floor} · {c.section.toLowerCase()}</p>
          </div>
          {onWatch && live && (
            <button type="button" onClick={onWatch} className="shrink-0 rounded-full border border-foreground/20 px-3 py-1 text-xs font-medium hover:bg-foreground hover:text-background">
              Watch large
            </button>
          )}
        </div>
        {!compact && (
          <dl className="mt-3 grid grid-cols-3 gap-2 text-center sm:grid-cols-5">
            {[
              ["fps", c.fps?.toFixed(1) ?? "n/a"],
              ["people", c.people ?? "n/a"],
              ["products", c.products ?? "n/a"],
              ["bags", c.bags ?? "n/a"],
              ["latency", c.latency_ms ? `${Math.round(c.latency_ms)} ms` : "n/a"],
            ].map(([k, v]) => (
              <div key={k} className="rounded-xl bg-surface-2 p-2">
                <dt className="label-mono">{k}</dt>
                <dd className="mt-0.5 text-sm font-semibold">{v}</dd>
              </div>
            ))}
          </dl>
        )}
      </div>
    </article>
  );
}

export function ErrorNote({ error, onRetry }: { error: string; onRetry?: () => void }) {
  return (
    <div className="flex flex-wrap items-center gap-3">
      <Alert>{error}</Alert>
      {onRetry && (
        <Button variant="secondary" onClick={onRetry}>
          Try again
        </Button>
      )}
    </div>
  );
}

export function LoadingNote({ text }: { text: string }) {
  return (
    <p className="meta flex items-center gap-2">
      <Spinner /> {text}
    </p>
  );
}

export { BEHAVIOR_LABEL, confidenceWord, STATUS_LABEL };
