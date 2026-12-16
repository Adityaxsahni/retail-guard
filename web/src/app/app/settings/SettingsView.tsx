"use client";

import Link from "next/link";
import { useState } from "react";

import { ArrowRightIcon, EyeOffIcon, GaugeIcon, HomeIcon, PersonIcon, ShieldIcon, SignOutIcon } from "@/components/icons";
import { AppHead, ErrorNote, LangSwitch, LoadingNote } from "@/components/staff";
import { Alert, Button, Chip, Input, Label, Spinner } from "@/components/ui";
import { usePoll, useSession } from "@/lib/session";
import type { StoreConfig } from "@/lib/types";

export const CONSENT_NOTICE =
  "CCTV with face recognition in use. This store recognises returning visitors to prevent theft. We keep a coded face template (not a photo) for up to {days} days after your last visit and never sell or share it. Staff, not the system, decide any action. To opt out or have your data deleted, ask at the billing counter.";

/** Face recognition: off until the consent notice is confirmed; retention; watch alerts; erase all. */
function FaceSettings({ cfg, admin, onSaved }: { cfg: StoreConfig; admin: boolean; onSaved: () => void }) {
  const { backend, toast } = useSession();
  const num = (k: string) => Number(cfg.settings[k] ?? cfg.defaults[k] ?? 0);
  const [signage, setSignage] = useState(num("face.signage_confirmed") === 1);
  const [threshold, setThreshold] = useState(String(num("face.match_threshold")));
  const [days, setDays] = useState(String(num("face.retention_days")));
  const [watchDays, setWatchDays] = useState(String(num("face.watch_retention_days")));
  const [alerts, setAlerts] = useState(num("face.watch_alerts") === 1);
  const [wipe, setWipe] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const on = num("face.enabled") === 1 && num("face.signage_confirmed") === 1;

  async function save(values: Record<string, number>, done: string) {
    if (!backend) return;
    setBusy(true);
    setErr(null);
    try {
      await backend.updateSettings(values);
      toast(done);
      onSaved();
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section aria-labelledby="faces" className={`rounded-2xl bg-surface p-5 ${on ? "border-[1.5px] border-foreground" : "border border-border"}`}>
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 id="faces" className="display text-3xl">
          Face <em>recognition</em>
        </h2>
        <Chip tone={on ? "warning" : "tag"}>{on ? "on" : "off"}</Chip>
      </div>
      <p className="mt-1 text-sm text-ink-soft">
        Recognises returning visitors from a coded face template (128 numbers, encrypted). No face picture is kept and frames leave the camera with heads blurred. A match only informs staff.
      </p>
      {!cfg.privacy.face_key_set && on && (
        <div className="mt-3">
          <Alert tone="warning">FACE_KEY is not set on the server, so the encryption key is derived from the login secret. Set FACE_KEY before a real deployment.</Alert>
        </div>
      )}
      <div className="mt-4 rounded-xl bg-surface-2 p-4">
        <p className="label-mono">consent notice for the entrance (DPDP Act 2023)</p>
        <p className="mt-2 text-sm leading-relaxed">{CONSENT_NOTICE.replace("{days}", days || "30")}</p>
        <label className="mt-3 flex items-start gap-2 text-sm">
          <input type="checkbox" className="mt-1 size-4" checked={signage} disabled={!admin} onChange={(e) => setSignage(e.target.checked)} />
          <span>This notice (in English and Hindi) is up at every entrance, before the first camera, and staff at billing can take opt-out and erasure requests.</span>
        </label>
      </div>
      <div className="mt-4 grid gap-4 sm:grid-cols-2">
        <div>
          <Label htmlFor="fthr">Match threshold</Label>
          <Input id="fthr" type="number" min={0.2} max={0.9} step={0.01} disabled={!admin} value={threshold} onChange={(e) => setThreshold(e.target.value)} />
          <p className="meta mt-1">Cosine similarity. Higher = fewer wrong matches, more missed ones. default {String(cfg.defaults["face.match_threshold"])}</p>
        </div>
        <div>
          <Label htmlFor="fdays">Keep visitors (days)</Label>
          <Input id="fdays" type="number" min={1} max={365} step={1} disabled={!admin} value={days} onChange={(e) => setDays(e.target.value)} />
          <p className="meta mt-1">Deleted after this many days without a visit.</p>
        </div>
        <div>
          <Label htmlFor="fwdays">Keep watchlist (days)</Label>
          <Input id="fwdays" type="number" min={1} max={730} step={1} disabled={!admin} value={watchDays} onChange={(e) => setWatchDays(e.target.value)} />
          <p className="meta mt-1">Watchlisted profiles expire too.</p>
        </div>
        <label className="flex items-center gap-2 self-center text-sm">
          <input type="checkbox" className="size-4" checked={alerts} disabled={!admin} onChange={(e) => setAlerts(e.target.checked)} />
          Tell staff when a watchlisted visitor comes in
        </label>
      </div>
      {err && (
        <div className="mt-4">
          <Alert>{err}</Alert>
        </div>
      )}
      {admin && (
        <div className="mt-5 flex flex-wrap items-center gap-3">
          <Button
            disabled={busy}
            onClick={() =>
              save(
                {
                  "face.signage_confirmed": signage ? 1 : 0,
                  "face.match_threshold": Number(threshold),
                  "face.retention_days": Number(days),
                  "face.watch_retention_days": Number(watchDays),
                  "face.watch_alerts": alerts ? 1 : 0,
                  ...(signage ? {} : { "face.enabled": 0 }),
                },
                "Face recognition settings saved",
              )
            }
          >
            {busy && <Spinner />} Save
          </Button>
          {on ? (
            <Button variant="secondary" disabled={busy} onClick={() => save({ "face.enabled": 0 }, "Face recognition turned off")}>
              Turn off
            </Button>
          ) : (
            <Button variant="accent" disabled={busy || !signage} onClick={() => save({ "face.signage_confirmed": 1, "face.enabled": 1 }, "Face recognition turned on")}>
              Turn on
            </Button>
          )}
        </div>
      )}
      {admin && (
        <div className="mt-5 border-t border-border pt-4">
          <p className="label-mono">erase every visitor profile</p>
          <div className="mt-2 flex flex-col gap-2 sm:flex-row">
            <Input value={wipe} onChange={(e) => setWipe(e.target.value)} placeholder="reason, e.g. stopping recognition" aria-label="Reason to erase all profiles" />
            <Button
              variant="danger"
              disabled={busy || wipe.trim().length < 3}
              onClick={async () => {
                if (!backend) return;
                setBusy(true);
                setErr(null);
                try {
                  const r = await backend.eraseAllVisitors(wipe);
                  toast(`${r.erased} visitor profiles erased`);
                  setWipe("");
                } catch (e) {
                  setErr((e as Error).message);
                } finally {
                  setBusy(false);
                }
              }}
            >
              Erase all
            </Button>
          </div>
        </div>
      )}
      <Link href="/app/visitors/" className="mt-4 inline-block text-sm font-semibold text-accent hover:underline">
        Recognised visitors →
      </Link>
    </section>
  );
}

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
              { href: "/app/visitors/", icon: PersonIcon, label: "Visitors", meta: "face recognition, watchlist, erasure" },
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

          {cfg.data && <FaceSettings cfg={cfg.data} admin={admin} onSaved={() => { cfg.reload(); bump(); }} />}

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
                  <span className="text-ink-soft">Face pictures stored</span>
                  <Chip tone="success">{cfg.data.privacy.face_images_stored ? "yes" : "never"}</Chip>
                </li>
                <li className="flex items-center justify-between gap-3">
                  <span className="text-ink-soft">Face recognition</span>
                  <Chip tone={cfg.data.privacy.face_recognition ? "warning" : "tag"}>{cfg.data.privacy.face_recognition ? "on · encrypted embeddings" : "off"}</Chip>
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
