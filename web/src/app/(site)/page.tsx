import type { Metadata } from "next";
import Link from "next/link";

import {
  ArrowRightIcon,
  CartIcon,
  CctvIcon,
  ChatIcon,
  ClipIcon,
  EyeOffIcon,
  LockIcon,
  PersonIcon,
  PoseIcon,
  SearchIcon,
  ShieldIcon,
  SkeletonFigure,
  TillIcon,
} from "@/components/icons";
import { Chip, Eyebrow, HatchTile } from "@/components/ui";
import { SITE_DESCRIPTION } from "@/lib/site";

export const metadata: Metadata = {
  title: { absolute: "Retail Guard: CCTV theft and billing checks for small stores" },
  description: SITE_DESCRIPTION,
};

const SIGNALS = [
  { icon: CctvIcon, name: "CCTV", meta: "the cameras you have" },
  { icon: PoseIcon, name: "Pose", meta: "17 body points" },
  { icon: CartIcon, name: "Cart", meta: "vs the bill" },
  { icon: LockIcon, name: "Hold", meta: "staff decides" },
];

const FACTS = [
  { label: "Evidence clip", value: "10 s, heads blurred" },
  { label: "Who decides", value: "A supervisor" },
  { label: "Customer known as", value: "A pass code" },
  { label: "Right now", value: "Till on hold, 1", dot: true },
];

const TRAITS = [
  { icon: EyeOffIcon, title: "No face pictures", text: "Heads are blurred on the camera box before anything is saved. Optional face recognition keeps only an encrypted template." },
  { icon: PersonIcon, title: "Human decides", text: "An alert is a request to review a clip, never an accusation." },
  { icon: ShieldIcon, title: "Narrow hold", text: "Only one till, only for that customer, only until a supervisor decides." },
];

const STEPS = [
  { title: "Pass scanned at the door", meta: "entry camera · temporary track id · no name", text: "The shopper's camera track is linked to the pass code they scan. Nothing else about them is stored." },
  { title: "Movement looks wrong", meta: "yolov8-pose · st-gcn · 2 s windows", text: "The camera box reads body points and flags possible concealment or damage, then saves 5 s before and 5 s after." },
  { title: "Staff get a silent alert", meta: "dashboard · phone app · english, hindi, hinglish", text: "The clip, the alert text and the shopper's virtual cart arrive on the staff app within a second or two." },
  { title: "The till waits for a person", meta: "pos hold · clear · surrendered · paid · escalate", text: "When the pass is scanned at billing, checkout pauses until a supervisor decides. Every decision is logged." },
];

const PROMISES = [
  ["Built for kirana budgets", "Runs on the store's existing RTSP cameras and one small computer. No shelf sensors, no special cameras."],
  ["Honest about accuracy", "Every number on this site is measured, with what it was measured on. Synthetic results are labelled synthetic."],
  ["Plain language for staff", "Alerts read like a colleague wrote them, in English, Hindi or Hinglish, and search understands \"kal ke damage alerts\"."],
  ["Privacy law in mind", "Designed around India's DPDP Act 2023: notice, minimal data, short retention and a full audit log."],
];

export default function HomePage() {
  return (
    <>
      <section className="mx-auto grid max-w-6xl items-center gap-12 px-4 pb-20 pt-14 sm:px-6 sm:pt-20 lg:grid-cols-[1.1fr_0.9fr]">
        <div>
          <Eyebrow className="animate-rise">Retail Guard · DrishtiCart</Eyebrow>
          <h1 className="display animate-rise mt-4 text-6xl [animation-delay:60ms] sm:text-7xl lg:text-8xl">
            Your cameras.
            <br />
            Your <em>call</em>.
          </h1>
          <p className="animate-rise mt-6 max-w-lg text-base leading-relaxed text-ink-soft [animation-delay:120ms] sm:text-lg">
            Retail Guard watches body movement on the CCTV a small store already has, keeps a virtual cart for each shopper and
            compares it with the bill. When something looks wrong, staff get a 10-second clip and that customer&apos;s checkout waits
            for a person to decide.
          </p>
          <div className="animate-rise mt-8 flex flex-wrap items-center gap-3 [animation-delay:180ms]">
            <Link
              href="/app/login/"
              className="group inline-flex items-center gap-2 rounded-full bg-foreground px-7 py-3.5 text-base font-medium text-background transition hover:bg-foreground/85"
            >
              Open the staff app
              <ArrowRightIcon className="size-5 transition group-hover:translate-x-0.5" />
            </Link>
            <Link href="/how-it-works/" className="inline-flex items-center rounded-full border border-foreground/25 px-6 py-3.5 text-base transition hover:border-foreground">
              See how it works
            </Link>
          </div>
          <p className="meta mt-5">no face pictures · no automatic blocking · works offline inside the store</p>
        </div>

        <div className="animate-rise mx-auto w-full max-w-sm [animation-delay:240ms]">
          <div className="overflow-hidden rounded-2xl border-[1.5px] border-foreground bg-surface shadow-card-lg">
            <HatchTile caption="cam-1-electro · heads blurred" className="grid h-44 place-items-center">
              <Chip tone="accent" className="absolute left-3 top-3">
                possible concealment
              </Chip>
              <span className="absolute right-3 top-3 rounded-full bg-background px-3 py-1 font-mono text-[0.625rem]">91% · high</span>
              <SkeletonFigure reach className="h-32 w-28" />
            </HatchTile>
            <div className="flex items-end justify-between gap-3 p-4">
              <div>
                <p className="display text-3xl">Customer C-1003</p>
                <p className="meta mt-1">floor 1 · electronics · 6 min ago</p>
              </div>
              <span className="rounded-full bg-accent px-4 py-1.5 text-sm font-medium text-accent-foreground">Review</span>
            </div>
          </div>
          <ul className="mt-3 grid grid-cols-2 gap-3">
            {SIGNALS.map(({ icon: Icon, name, meta }) => (
              <li key={name} className="flex items-center gap-3 rounded-2xl border border-dashed border-faint p-3.5">
                <span className="grid size-9 shrink-0 place-items-center rounded-full bg-chip text-foreground">
                  <Icon className="size-[18px]" />
                </span>
                <div className="min-w-0">
                  <p className="display text-xl leading-none">{name}</p>
                  <p className="label-mono mt-1">{meta}</p>
                </div>
              </li>
            ))}
          </ul>
        </div>
      </section>

      <section aria-labelledby="problem" className="reveal mx-auto max-w-6xl px-4 sm:px-6">
        <Eyebrow>The problem</Eyebrow>
        <h2 id="problem" className="display mt-2 text-5xl">
          Losses at the till, and tools <em>built for</em> big chains.
        </h2>
        <ul className="mt-8 grid gap-3 md:grid-cols-3">
          {[
            ["Shoplifting and missed scans", "Small and mid-size stores lose stock to items hidden in bags and to items that never get scanned at billing."],
            ["Expensive systems", "Checkout-free and AI loss-prevention systems need many special cameras or sensors. A kirana or a two-floor mart cannot pay for them."],
            ["Face matching is risky", "Acting automatically on face matches can accuse the wrong person and conflicts with India's DPDP Act 2023. Here a match only tells staff."],
          ].map(([t, d], i) => (
            <li key={t} className={`rounded-2xl bg-surface p-5 ${i === 0 ? "border-[1.5px] border-foreground" : "border border-border"}`}>
              <span className="font-mono text-sm text-accent">0{i + 1}</span>
              <h3 className="display mt-2 text-2xl">{t}</h3>
              <p className="mt-1 text-sm leading-relaxed text-ink-soft">{d}</p>
            </li>
          ))}
        </ul>
      </section>

      {/* One alert, laid out like a detail screen. */}
      <section aria-labelledby="alert" className="reveal mx-auto mt-24 max-w-6xl px-4 sm:px-6">
        <div className="grid overflow-hidden rounded-3xl border border-border bg-surface lg:grid-cols-2">
          <HatchTile caption="10 s clip · 5 s before, 5 s after · heads blurred" className="grid min-h-64 place-items-center lg:min-h-full">
            <span className="absolute right-4 top-4 rounded-full bg-background px-4 py-1.5 text-sm font-medium">On hold</span>
            <Chip tone="accent" className="absolute left-4 top-4">
              staff review needed
            </Chip>
            <div className="flex items-end gap-6">
              <SkeletonFigure className="h-36 w-28 opacity-60" />
              <SkeletonFigure reach className="h-40 w-32" />
            </div>
          </HatchTile>
          <div className="p-6 sm:p-8">
            <Eyebrow>Every alert</Eyebrow>
            <h2 id="alert" className="display mt-2 text-4xl sm:text-5xl">
              Calm, clear, and <em>fair</em>.
            </h2>
            <div className="mt-4 flex flex-wrap gap-2">
              <Chip tone="tag">clip with blurred heads</Chip>
              <Chip tone="tag">cart vs bill</Chip>
              <Chip tone="tag">english · हिंदी · hinglish</Chip>
            </div>
            <blockquote className="mt-5 rounded-2xl bg-surface-2 p-4 text-sm leading-relaxed text-ink-soft">
              Customer C-1003 may have hidden an item (pocket or bag) on floor 1, Electronics at 5:42 pm (model confidence 91%). Their
              checkout is on HOLD until staff review the clip. Please review the 10-second clip before deciding.
            </blockquote>
            <dl className="mt-5 grid grid-cols-2 overflow-hidden rounded-2xl border border-border">
              {FACTS.map(({ label, value, dot }, i) => (
                <div key={label} className={`p-3.5 ${i % 2 ? "border-l border-border" : ""} ${i > 1 ? "border-t border-border" : ""} ${dot ? "bg-surface-2" : ""}`}>
                  <dt className="label-mono">{label}</dt>
                  <dd className="mt-1 flex items-center gap-1.5 text-sm font-semibold">
                    {dot && <span aria-hidden className="size-1.5 rounded-full bg-amber" />}
                    {value}
                  </dd>
                </div>
              ))}
            </dl>
            <ul className="mt-6 space-y-3">
              {TRAITS.map(({ icon: Icon, title, text }) => (
                <li key={title} className="flex gap-3">
                  <span className="grid size-8 shrink-0 place-items-center rounded-full bg-chip text-foreground">
                    <Icon className="size-4" />
                  </span>
                  <p className="text-sm leading-relaxed text-ink-soft">
                    <span className="font-semibold text-foreground">{title}.</span> {text}
                  </p>
                </li>
              ))}
            </ul>
            <div className="mt-6 flex items-center gap-3">
              <Link href="/app/incidents/" className="flex-1 rounded-full bg-foreground py-3.5 text-center text-sm font-medium text-background transition hover:bg-foreground/85">
                Review alerts in the staff app
              </Link>
              <Link href="/features/" aria-label="See all features" className="grid size-12 place-items-center rounded-full border border-foreground/40 transition hover:border-foreground">
                <ArrowRightIcon className="size-5 -rotate-45" />
              </Link>
            </div>
          </div>
        </div>
      </section>

      <section aria-labelledby="how" className="reveal mx-auto mt-24 max-w-6xl px-4 sm:px-6">
        <Eyebrow>How it works</Eyebrow>
        <h2 id="how" className="display mt-2 text-5xl">
          Four steps, <em>one</em> decision.
        </h2>
        <ol className="mt-8 grid gap-3">
          {STEPS.map(({ title, meta, text }, i) => (
            <li
              key={title}
              className={`card-lift flex flex-col gap-4 rounded-2xl border bg-surface p-4 sm:flex-row sm:items-center ${i === 0 ? "border-[1.5px] border-foreground" : "border-border"}`}
            >
              <div className="flex gap-1.5">
                {[0, 1, 2].map((k) => (
                  <HatchTile key={k} className="size-11 rounded-lg" />
                ))}
              </div>
              <div className="flex-1">
                <h3 className="display text-2xl">{title}</h3>
                <p className="meta">{meta}</p>
                <p className="mt-1 text-sm text-ink-soft">{text}</p>
              </div>
              <span className="font-mono text-sm text-accent">0{i + 1}</span>
            </li>
          ))}
        </ol>
        <p className="mt-5">
          <Link href="/how-it-works/" className="text-sm font-semibold text-accent hover:underline">
            The full pipeline and incident life cycle →
          </Link>
        </p>
      </section>

      {/* The till: pass in, check, hold or bill. */}
      <section aria-labelledby="till" className="reveal mx-auto mt-24 max-w-6xl px-4 sm:px-6">
        <div className="grid items-center gap-10 lg:grid-cols-2">
          <div>
            <Eyebrow>At the billing counter</Eyebrow>
            <h2 id="till" className="display mt-2 text-5xl">
              The till asks <em>before</em> it bills.
            </h2>
            <p className="mt-4 max-w-md leading-relaxed text-ink-soft">
              The billing app makes one call when a pass is scanned. With no open alert, billing carries on in a few milliseconds. With
              one, the cashier sees a quiet hold screen and the supervisor gets the clip. Items the camera saw but the bill missed are
              listed for the cashier, never held on their own.
            </p>
            <p className="meta mt-4">pos/check-flag · 423 locked while on hold · fail-open or fail-closed, your choice</p>
          </div>
          <div className="grid-paper relative overflow-hidden rounded-3xl border border-border p-6 sm:p-8">
            <ol className="flex items-center justify-between gap-2">
              {[
                { icon: TillIcon, label: "Pass scanned" },
                { icon: SearchIcon, label: "Flag checked" },
                { icon: LockIcon, label: "Hold or bill" },
              ].map(({ icon: Icon, label }, i) => (
                <li key={label} className="flex flex-1 items-center gap-2">
                  <div className="flex flex-1 flex-col items-center gap-2 text-center">
                    <span className={`grid size-16 place-items-center rounded-2xl shadow-card ${i === 2 ? "bg-foreground text-background" : "bg-background text-foreground"}`}>
                      <Icon className="size-7" />
                    </span>
                    <span className="label-mono !text-foreground">{label}</span>
                  </div>
                  {i < 2 && <ArrowRightIcon aria-hidden className="size-5 shrink-0 text-muted" />}
                </li>
              ))}
            </ol>
            <div className="mt-6 rounded-2xl bg-background p-4 shadow-card">
              <div className="flex items-center gap-2">
                <span aria-hidden className="pin size-2 rounded-full bg-accent" />
                <p className="label-mono !text-accent">Counter 1 · hold pending staff review</p>
              </div>
              <ul className="mt-3 space-y-1.5 text-sm">
                <li className="flex justify-between">
                  <span className="text-ink-soft">Maggi 2-Minute Noodles × 2</span>
                  <span className="font-mono text-xs text-success">scanned</span>
                </li>
                <li className="flex justify-between">
                  <span className="text-ink-soft">Printed silk scarf</span>
                  <span className="font-mono text-xs text-success">scanned</span>
                </li>
                <li className="flex justify-between">
                  <span className="font-semibold">USB-C cable 1m</span>
                  <span className="font-mono text-xs text-accent">not scanned</span>
                </li>
              </ul>
            </div>
          </div>
        </div>
      </section>

      <section aria-labelledby="more" className="reveal mx-auto mt-24 max-w-6xl px-4 sm:px-6">
        <Eyebrow>Also inside</Eyebrow>
        <h2 id="more" className="display mt-2 text-5xl">
          The rest of the <em>toolkit</em>.
        </h2>
        <ul className="mt-8 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {[
            { icon: ClipIcon, t: "Evidence you can trust", d: "H.264 clips with a SHA-256 hash, deleted 30 days after the incident closes." },
            { icon: ChatIcon, t: "Alerts in three languages", d: "English, Hindi and Hinglish text, generated from the incident, never accusing." },
            { icon: SearchIcon, t: "Ask in plain words", d: "\"open concealment alerts on floor 1 today\" or \"kitne damage alerts kal\"." },
            { icon: CctvIcon, t: "Camera health", d: "FPS, people count and heartbeat for every camera, so you know when one goes dark." },
            { icon: PersonIcon, t: "Roles", d: "Cashier, supervisor and admin, each seeing only what they need." },
            { icon: ShieldIcon, t: "Audit log", d: "Who cleared, escalated or overrode what, when and why." },
          ].map(({ icon: Icon, t, d }) => (
            <li key={t} className="card-lift rounded-2xl border border-border bg-surface p-5">
              <span className="grid size-10 place-items-center rounded-full bg-chip">
                <Icon className="size-5" />
              </span>
              <h3 className="display mt-3 text-2xl">{t}</h3>
              <p className="mt-1 text-sm leading-relaxed text-ink-soft">{d}</p>
            </li>
          ))}
        </ul>
      </section>

      <section aria-labelledby="why" className="reveal mx-auto mt-24 max-w-6xl px-4 sm:px-6">
        <Eyebrow>Why Retail Guard</Eyebrow>
        <h2 id="why" className="display mt-2 text-5xl">
          Security you can <em>explain</em>.
        </h2>
        <ul className="mt-8 grid gap-3 sm:grid-cols-2">
          {PROMISES.map(([title, text]) => (
            <li key={title} className="rounded-2xl border border-border bg-surface p-5">
              <h3 className="display text-2xl">{title}</h3>
              <p className="mt-1 text-sm leading-relaxed text-ink-soft">{text}</p>
            </li>
          ))}
        </ul>
      </section>

      <section className="reveal mx-auto mt-24 max-w-6xl px-4 sm:px-6">
        <div className="rounded-3xl bg-foreground px-6 py-14 text-center text-background sm:px-12">
          <p className="eyebrow !text-[#f0a48f]">Staff app · phone and desktop</p>
          <h2 className="display mt-3 text-5xl sm:text-6xl">
            See it from the <em>supervisor&apos;s</em> side.
          </h2>
          <p className="mx-auto mt-3 max-w-xl text-background/80">
            Sign in to your store: review a held checkout, watch the clip, decide, and search the week&apos;s incidents in plain language.
          </p>
          <Link
            href="/app/login/"
            className="mt-8 inline-flex items-center gap-2 rounded-full bg-accent px-8 py-3.5 font-medium text-accent-foreground transition hover:bg-accent/90"
          >
            Sign in to the staff app
            <ArrowRightIcon className="size-5" />
          </Link>
        </div>
      </section>
    </>
  );
}
