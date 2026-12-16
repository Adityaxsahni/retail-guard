import type { Metadata } from "next";
import Image from "next/image";

import { ArrowRightIcon, CctvIcon, DatabaseIcon, PersonIcon, PoseIcon, TillIcon } from "@/components/icons";
import { Chip, PageHead, SectionHead } from "@/components/ui";

export const metadata: Metadata = {
  title: "How it works",
  description: "From a CCTV frame to a staff decision: pose estimation, ST-GCN action recognition, a 10-second ring buffer, a signed webhook, Redis, PostgreSQL and a POS hold.",
};

const PIPELINE = [
  { icon: CctvIcon, t: "CCTV camera", d: "Existing RTSP cameras. 15 fps is enough." },
  { icon: PoseIcon, t: "Edge box", d: "YOLOv8-pose + ByteTrack. Heads blurred here." },
  { icon: PoseIcon, t: "ST-GCN", d: "30-frame windows: normal, concealment, damage." },
  { icon: DatabaseIcon, t: "Store server", d: "FastAPI, PostgreSQL, Redis flag cache." },
  { icon: TillIcon, t: "Staff and till", d: "Live alert to staff, hold at billing." },
];

const STAGES = [
  {
    k: "edge/worker.py",
    t: "Detect, track, decide whether to alert",
    d: "An alert is raised only when the ST-GCN probability passes the threshold on 2 of the last 3 windows. A 30-second cool-down stops repeat alerts for the same person and behaviour. People too small or with too few visible joints are skipped.",
  },
  {
    k: "edge/ring_buffer.py",
    t: "Keep 5 seconds before, 5 after",
    d: "The last 5 seconds of frames are always in memory. When an alert fires, the worker records 5 more, writes one H.264 clip, hashes it and uploads it with the incident over a signed webhook.",
  },
  {
    k: "server/main.py",
    t: "One source of truth",
    d: "PostgreSQL holds incidents, clips, carts, holds and the audit log (Alembic migrations). Redis caches each customer's flag so the till check is fast, and carries live events to every open dashboard over WebSocket.",
  },
  {
    k: "pos/interlock.py",
    t: "Ask before billing",
    d: "The billing software calls /api/pos/check-flag when a pass is scanned. With an open alert it gets 423 Locked and shows the hold screen. If the server is unreachable, the store chooses fail-open or fail-closed.",
  },
];

const LIFECYCLE = [
  { a: "Clear (false alarm)", s: <Chip tone="success">resolved · false positive</Chip>, h: "Released", c: "Unchanged" },
  { a: "Item surrendered", s: <Chip tone="success">resolved · surrendered</Chip>, h: "Released", c: "Marked returned" },
  { a: "Customer paid", s: <Chip tone="success">resolved · paid</Chip>, h: "Released", c: "Billed" },
  { a: "Escalate", s: <Chip tone="warning">escalated</Chip>, h: "Stays until resolved", c: "Unchanged" },
  { a: "Supervisor override at the till", s: <Chip tone="tag">unchanged, logged</Chip>, h: "Released, with a reason", c: "Unchanged" },
];

export default function HowItWorksPage() {
  return (
    <>
      <PageHead
        eyebrow="How it works"
        title={
          <>
            From a CCTV frame to a <em>person&apos;s</em> decision.
          </>
        }
        lead="Video stays inside the store. A small computer next to the recorder reads poses, the store server keeps the records, and staff see alerts on the dashboard or their phone."
      />

      <div className="mx-auto max-w-6xl space-y-24 px-4 sm:px-6">
        <section aria-labelledby="pipe" className="reveal">
          <SectionHead
            id="pipe"
            eyebrow="The pipeline"
            title={
              <>
                Five stops, <em>under</em> two seconds.
              </>
            }
          />
          <ol className="mt-8 grid gap-3 md:grid-cols-5">
            {PIPELINE.map(({ icon: Icon, t, d }, i) => (
              <li key={t} className={`relative rounded-2xl bg-surface p-4 ${i === 2 ? "border-[1.5px] border-foreground" : "border border-border"}`}>
                <div className="flex items-center justify-between">
                  <span className={`grid size-10 place-items-center rounded-full ${i === 2 ? "bg-foreground text-background" : "bg-chip"}`}>
                    <Icon className="size-5" />
                  </span>
                  <span className="font-mono text-sm text-accent">0{i + 1}</span>
                </div>
                <h3 className="display mt-3 text-2xl">{t}</h3>
                <p className="mt-1 text-sm text-ink-soft">{d}</p>
                {i < PIPELINE.length - 1 && <ArrowRightIcon aria-hidden className="absolute -right-3 top-1/2 hidden size-5 -translate-y-1/2 rounded-full bg-background text-muted md:block" />}
              </li>
            ))}
          </ol>
          <figure className="mt-8 overflow-hidden rounded-3xl border border-border bg-surface p-3 sm:p-5">
            <Image src="/architecture.png" alt="Architecture: cameras, edge worker, FastAPI server with Redis and PostgreSQL, staff dashboard and POS terminal" width={1600} height={366} className="h-auto w-full" />
            <figcaption className="meta mt-3 px-1">architecture of the v2 system, rendered from the project&apos;s diagram source</figcaption>
          </figure>
        </section>

        <section aria-labelledby="stages" className="reveal">
          <SectionHead
            id="stages"
            eyebrow="Inside each stage"
            title={
              <>
                What the code <em>actually</em> does.
              </>
            }
          />
          <ul className="mt-8 grid gap-3 md:grid-cols-2">
            {STAGES.map((s) => (
              <li key={s.k} className="card-lift rounded-2xl border border-border bg-surface p-5">
                <p className="eyebrow">{s.k}</p>
                <h3 className="display mt-2 text-2xl">{s.t}</h3>
                <p className="mt-2 text-sm leading-relaxed text-ink-soft">{s.d}</p>
              </li>
            ))}
          </ul>
        </section>

        <section aria-labelledby="life" className="reveal">
          <SectionHead
            id="life"
            eyebrow="Incident life cycle"
            title={
              <>
                Only a <em>person</em> ends a hold.
              </>
            }
            lead="A hold exists only while an incident is waiting for a person. After a supervisor override, re-scans of the same customer on that till pass for 15 minutes, so nobody is held twice for the same thing."
          />
          <div className="mt-6 overflow-x-auto rounded-2xl border border-border bg-surface">
            <table className="table-plain min-w-[640px]">
              <thead>
                <tr>
                  <th>Staff action</th>
                  <th>Incident becomes</th>
                  <th>Checkout hold</th>
                  <th>Cart item</th>
                </tr>
              </thead>
              <tbody>
                {LIFECYCLE.map((r) => (
                  <tr key={r.a}>
                    <td className="font-medium !text-foreground">{r.a}</td>
                    <td>{r.s}</td>
                    <td>{r.h}</td>
                    <td>{r.c}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section aria-labelledby="unscanned" className="reveal grid items-center gap-10 lg:grid-cols-2">
          <SectionHead
            id="unscanned"
            eyebrow="Unscanned items"
            title={
              <>
                A list for the cashier, <em>not</em> a hold.
              </>
            }
            lead="At checkout the server compares the virtual cart with the scanned lines. Items picked on camera but missing from the bill raise a low-severity incident. The cashier sees the list and can scan the items or accept the difference."
          />
          <div className="rounded-2xl border border-border bg-surface p-5">
            <p className="label-mono">Counter 2 · customer C-0988</p>
            <ul className="mt-3 divide-y divide-border text-sm">
              <li className="flex justify-between py-2"><span className="text-ink-soft">Britannia Good Day Cashew × 2</span><Chip tone="success">scanned</Chip></li>
              <li className="flex justify-between py-2"><span className="font-semibold">Dove Shampoo 180ml</span><Chip tone="danger">not scanned</Chip></li>
            </ul>
            <p className="meta mt-3">cashier scanned the shampoo · resolved as paid</p>
          </div>
        </section>

        <section aria-labelledby="roles" className="reveal">
          <SectionHead
            id="roles"
            eyebrow="Who can do what"
            title={
              <>
                Three roles, <em>clear</em> limits.
              </>
            }
          />
          <ul className="mt-8 grid gap-3 md:grid-cols-3">
            {[
              ["Cashier", "Scan passes, bill, see the hold screen and the cart vs bill list."],
              ["Supervisor", "Everything a cashier can, plus watch clips, resolve or escalate incidents and override a hold with a reason."],
              ["Admin", "Everything, plus thresholds, clip length, cool-down, which behaviours hold the till, and cameras."],
            ].map(([r, d], i) => (
              <li key={r} className={`rounded-2xl bg-surface p-5 ${i === 1 ? "border-[1.5px] border-foreground" : "border border-border"}`}>
                <PersonIcon className="size-6 text-accent" />
                <h3 className="display mt-2 text-2xl">{r}</h3>
                <p className="mt-1 text-sm text-ink-soft">{d}</p>
              </li>
            ))}
          </ul>
        </section>
      </div>
    </>
  );
}
