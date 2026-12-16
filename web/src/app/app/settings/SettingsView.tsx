"use client";

import Link from "next/link";
import { useState } from "react";

import { ArrowRightIcon, EyeOffIcon, GaugeIcon, HomeIcon, PersonIcon, ShieldIcon, SignOutIcon } from "@/components/icons";
import { AppHead, ErrorNote, LangSwitch, LoadingNote } from "@/components/staff";
import { Alert, Button, Chip, Input, Label, Spinner } from "@/components/ui";
import { usePoll, useSession } from "@/lib/session";

const TUNABLE: { key: string; label: string; help: string; min: number; max: number; step: number; unit?: string }[] = [
  { key: "threshold.CONCEALMENT", label: "Concealment threshold", help: "Higher means fewer alerts and fewer false alarms.", min: 0.3, max: 0.99, step: 0.01 },
  { key: "threshold.DAMAGE", label: "Damage threshold", help: "Same, for tearing or breaking motion.", min: 0.3, max: 0.99, step: 0.01 },
  { key: "buffer.pre_s", label: "Clip: seconds before", help: "Context before the event.", min: 1, max: 15, step: 1, unit: "s" },
  { key: "buffer.post_s", label: "Clip: seconds after", help: "Context after the event.", min: 1, max: 15, step: 1, unit: "s" },
  { key: "cooldown_s", label: "Cool-down", help: "One alert per person and behaviour in this time.", min: 5, max: 600, step: 5, unit: "s" },
  { key: "clip_retention_days", label: "Clip retention", help: "Delete clips of closed incidents after this.", min: 1, max: 365, step: 1, unit: "days" },
];

export function SettingsView() {
  const { user, can, backend, toast, bump, signOut } = useSession();
  const cfg = usePoll((b) => b.config(), [], 0);
  const [edits, setEdits] = useState<Record<string, string>>({});
  const [saving, setSaving] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const saved: Record<string, string> = cfg.data ? Object.fromEntries(TUNABLE.map((t) => [t.key, String(cfg.data!.settings[t.key] ?? "")])) : {};
  const values = { ...saved, ...edits };

  const admin = can("ADMIN");
  const changed = cfg.data ? TUNABLE.filter((t) => String(cfg.data!.settings[t.key]) !== values[t.key]) : [];

  async function save() {
    if (!backend) return;
    setSaving(true);
    setErr(null);
    try {
      const out: Record<string, number> = {};
      for (const t of changed) {
        const v = Number(values[t.key]);
        if (Number.isNaN(v) || v < t.min || v > t.max) throw new Error(`${t.label} must be between ${t.min} and ${t.max}.`);
        out[t.key] = v;
      }
      await backend.updateSettings(out);
      toast("Settings saved · edge boxes pick them up at the next heartbeat");
      setEdits({});
      cfg.reload();
      bump();
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="space-y-6">
      <AppHead
        eyebrow="Settings"
        title={
          <>
            Your store, <em>your</em> rules.
          </>
        }
        meta={cfg.data ? `${cfg.data.store.name} · ${cfg.data.store.code} · ${cfg.data.store.city}` : "loading…"}
      />

      <div className="grid gap-6 lg:grid-cols-[1fr_1.3fr]">
        <div className="space-y-4">
          <section className="rounded-2xl border-[1.5px] border-foreground bg-surface p-5">
            <div className="flex items-center gap-3">
              <span className="grid size-12 place-items-center rounded-full bg-foreground font-mono text-sm uppercase text-background">{user?.username.slice(0, 2)}</span>
              <div>
                <p className="display text-2xl leading-none">{user?.display_name}</p>
                <p className="meta mt-1">
                  {user?.role.toLowerCase()} · @{user?.username}
                </p>
              </div>
            </div>
            <Button variant="secondary" onClick={signOut} className="mt-4 w-full">
              <SignOutIcon className="size-4" /> Sign out
            </Button>
          </section>

          <section className="rounded-2xl border border-border bg-surface p-5">
            <p className="label-mono">alert language</p>
            <p className="mt-1 text-sm text-ink-soft">Alerts and incident text are written in this language for you. Others keep their own choice.</p>
            <div className="mt-3">
              <LangSwitch />
            </div>
          </section>

          <nav aria-label="More" className="overflow-hidden rounded-2xl border border-border bg-surface">
            {[
              { href: "/app/health/", icon: GaugeIcon, label: "System health", meta: "database, redis, edge boxes, storage" },
              { href: "/privacy/", icon: EyeOffIcon, label: "Privacy rules", meta: "what is stored, for how long" },
              { href: "/how-it-works/", icon: ShieldIcon, label: "How decisions work", meta: "incident life cycle" },
              { href: "/", icon: HomeIcon, label: "Website", meta: "retail guard home" },
            ].map(({ href, icon: Icon, label, meta }, i) => (
              <Link key={href} href={href} className={`flex items-center gap-3 p-4 hover:bg-surface-2 ${i ? "border-t border-border" : ""}`}>
                <span className="grid size-9 place-items-center rounded-full bg-chip">
                  <Icon className="size-4" />
                </span>
                <span className="flex-1">
                  <span className="block text-sm font-semibold">{label}</span>
                  <span className="meta">{meta}</span>
                </span>
                <ArrowRightIcon className="size-4 text-muted" />
              </Link>
            ))}
          </nav>

          <section className="rounded-2xl border border-dashed border-faint p-5">
            <p className="label-mono">install on your phone</p>
            <p className="mt-1 text-sm text-ink-soft">
              Open this page in Chrome or Safari, then choose <strong>Add to Home Screen</strong>. The staff app opens full screen with its own
              icon.
            </p>
          </section>
        </div>

        <div className="space-y-4">
          <section aria-labelledby="tune" className="rounded-2xl border border-border bg-surface p-5">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h2 id="tune" className="display text-3xl">
                Detection <em>settings</em>
              </h2>
              {!admin && <Chip tone="tag">read only · admin can change</Chip>}
            </div>
            <p className="mt-1 text-sm text-ink-soft">Defaults are starting guesses. Tune them on a week of your own normal shopping.</p>
            {cfg.error && <ErrorNote error={cfg.error} onRetry={cfg.reload} />}
            {cfg.loading && <LoadingNote text="loading settings…" />}
            {cfg.data && (
              <div className="mt-4 grid gap-4 sm:grid-cols-2">
                {TUNABLE.map((t) => (
                  <div key={t.key}>
                    <Label htmlFor={t.key}>
                      {t.label}
                      {t.unit ? ` (${t.unit})` : ""}
                    </Label>
                    <Input
                      id={t.key}
                      type="number"
                      min={t.min}
                      max={t.max}
                      step={t.step}
                      disabled={!admin}
                      value={values[t.key] ?? ""}
                      onChange={(e) => setEdits((v) => ({ ...v, [t.key]: e.target.value }))}
                    />
                    <p className="meta mt-1">
                      {t.help} default {String(cfg.data!.defaults[t.key])}
                    </p>
                  </div>
                ))}
              </div>
            )}
            {err && (
              <div className="mt-4">
                <Alert>{err}</Alert>
              </div>
            )}
            {admin && (
              <div className="mt-5 flex items-center gap-3">
                <Button onClick={save} disabled={saving || changed.length === 0}>
                  {saving && <Spinner />}
                  Save {changed.length ? `${changed.length} change${changed.length > 1 ? "s" : ""}` : "settings"}
                </Button>
                {changed.length > 0 && (
                  <Button variant="ghost" onClick={() => setEdits({})}>
                    Undo
                  </Button>
                )}
              </div>
            )}
          </section>

          {cfg.data && (
            <section className="rounded-2xl border border-border bg-surface p-5">
              <p className="label-mono">hold policy and privacy</p>
              <ul className="mt-3 space-y-2.5 text-sm">
                <li className="flex items-center justify-between gap-3">
                  <span className="text-ink-soft">Till hold policy</span>
                  <Chip tone="tag">{cfg.data.privacy.lock_policy}</Chip>
                </li>
                <li className="flex items-center justify-between gap-3">
                  <span className="text-ink-soft">Behaviours that hold the till</span>
                  <span className="flex gap-1.5">
                    {(cfg.data.settings.lock_on as string[]).map((b) => (
                      <Chip key={b} tone="accent">
                        {b.toLowerCase()}
                      </Chip>
                    ))}
                  </span>
                </li>
                <li className="flex items-center justify-between gap-3">
                  <span className="text-ink-soft">Faces stored</span>
                  <Chip tone="success">{cfg.data.privacy.faces_stored ? "yes" : "never"}</Chip>
                </li>
                <li className="flex items-center justify-between gap-3">
                  <span className="text-ink-soft">Customer names and phones</span>
                  <Chip tone={cfg.data.privacy.customer_pii_allowed ? "warning" : "success"}>{cfg.data.privacy.customer_pii_allowed ? "with consent" : "not stored"}</Chip>
                </li>
              </ul>
              <p className="meta mt-4 flex items-center gap-2">
                <PersonIcon className="size-4" /> the system flags; a person decides
              </p>
            </section>
          )}
        </div>
      </div>
    </div>
  );
}
