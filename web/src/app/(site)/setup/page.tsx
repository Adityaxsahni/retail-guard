import type { Metadata } from "next";

import { CctvIcon, DatabaseIcon, PersonIcon, PoseIcon, TillIcon } from "@/components/icons";
import { Alert, PageHead, SectionHead } from "@/components/ui";

export const metadata: Metadata = {
  title: "Setup and cost",
  description: "What a small store needs to run Retail Guard: existing CCTV, one small computer, staff phones, and a billing app that can call one API.",
};

const HARDWARE = [
  { icon: CctvIcon, t: "Cameras", w: "Existing CCTV with RTSP output", d: "Most IP cameras and NVRs offer RTSP. 720p at 15 fps is enough. Aisle and billing views work best from above shoulder height." },
  { icon: PoseIcon, t: "Edge box", w: "A mini PC or laptop with a recent CPU", d: "Measured 6.6 FPS for one stream on a laptop CPU at 960 px. More cameras need a GPU or a Jetson-class board (planned)." },
  { icon: DatabaseIcon, t: "Server", w: "Same machine as the edge box", d: "Runs FastAPI, Redis and PostgreSQL for one store. A Docker Compose file is included." },
  { icon: PersonIcon, t: "Staff devices", w: "Any phone or browser", d: "The staff app installs from the browser to the home screen. No app store needed." },
  { icon: TillIcon, t: "Entry pass", w: "Printed QR passes or a loyalty code", d: "Scanned at the entrance and at the till. No personal details needed." },
];

const STEPS = [
  { t: "Start the services", c: "docker compose up -d", d: "Starts PostgreSQL, Redis, the API and a simulated camera." },
  { t: "Add cameras", c: "Staff app → Settings → Cameras", d: "Add each camera's RTSP address, floor and section, and mark the entrance camera." },
  { t: "Start the edge worker", c: "python -m edge.worker --camera CAM-1-APPAREL --source rtsp://…", d: "One worker per camera stream." },
  { t: "Connect the till", c: "POST /api/pos/check-flag", d: "The billing app calls this before billing, or embeds pos/interlock.py." },
  { t: "Put up consent signs", c: "Entrance and billing counter", d: "Tell shoppers that CCTV is analysed for movement and, if you turn it on, face recognition; how long templates are kept, and who to ask to opt out or delete." },
  { t: "Tune on your own clips", c: "a week of normal shopping", d: "Check false alarms, then raise or lower thresholds in Settings." },
];

const SETTINGS = [
  ["Concealment threshold", "0.70", "Higher means fewer alerts and fewer false alarms. A guess until tuned."],
  ["Damage threshold", "0.75", "Same, for tearing or breaking motion."],
  ["Clip before / after", "5 s / 5 s", "Enough context for a fair decision."],
  ["Cool-down", "30 s", "One alert per person and behaviour per 30 seconds."],
  ["Behaviours that hold the till", "Concealment, damage", "Unscanned items never hold on their own."],
  ["Clip retention", "30 days", "Clips of closed incidents are deleted after this."],
];

export default function SetupPage() {
  return (
    <>
      <PageHead
        eyebrow="Setup and cost"
        title={
          <>
            What a small store <em>needs</em>.
          </>
        }
        lead="The design goal is to reuse what the store already has. Most stores need one extra small computer and nothing new on the shop floor."
      />

      <div className="mx-auto max-w-6xl space-y-20 px-4 sm:px-6">
        <section aria-labelledby="hw" className="reveal">
          <SectionHead
            id="hw"
            eyebrow="Hardware"
            title={
              <>
                Five parts, <em>four</em> you may already own.
              </>
            }
          />
          <ul className="mt-8 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {HARDWARE.map(({ icon: Icon, t, w, d }, i) => (
              <li key={t} className={`card-lift rounded-2xl bg-surface p-5 ${i === 1 ? "border-[1.5px] border-foreground" : "border border-border"}`}>
                <div className="flex items-center justify-between">
                  <span className="grid size-10 place-items-center rounded-full bg-chip">
                    <Icon className="size-5" />
                  </span>
                  {i === 1 && <span className="rounded-full bg-accent px-3 py-1 text-xs font-medium text-accent-foreground">the only new part</span>}
                </div>
                <h3 className="display mt-3 text-2xl">{t}</h3>
                <p className="meta">{w}</p>
                <p className="mt-2 text-sm leading-relaxed text-ink-soft">{d}</p>
              </li>
            ))}
          </ul>
        </section>

        <section aria-labelledby="cost" className="reveal">
          <SectionHead
            id="cost"
            eyebrow="Cost"
            title={
              <>
                Not priced <em>yet</em>, on purpose.
              </>
            }
          />
          <div className="mt-6">
            <Alert tone="info">
              We have not bought hardware for a real store, so we do not quote a cost. The software is open source; for a store that
              already has RTSP cameras, the only new hardware is the edge box. Real prices will be added after the first shop trial.
            </Alert>
          </div>
        </section>

        <section aria-labelledby="install" className="reveal">
          <SectionHead
            id="install"
            eyebrow="Install"
            title={
              <>
                Six steps to a <em>first</em> alert.
              </>
            }
          />
          <ol className="mt-8 grid gap-3">
            {STEPS.map((s, i) => (
              <li key={s.t} className="flex flex-col gap-3 rounded-2xl border border-border bg-surface p-4 sm:flex-row sm:items-center">
                <span className="font-mono text-sm text-accent sm:w-8">0{i + 1}</span>
                <div className="flex-1">
                  <h3 className="display text-2xl">{s.t}</h3>
                  <p className="mt-0.5 text-sm text-ink-soft">{s.d}</p>
                </div>
                <code className="code max-w-full self-start !rounded-xl !px-3 !py-2 text-xs sm:max-w-md sm:self-center">{s.c}</code>
              </li>
            ))}
          </ol>
        </section>

        <section aria-labelledby="run" className="reveal grid gap-10 lg:grid-cols-2">
          <SectionHead
            id="run"
            eyebrow="Run this website and app"
            title={
              <>
                One build, <em>every</em> screen.
              </>
            }
            lead="The website and the staff app are one Next.js project. It builds to static files that the Retail Guard API serves from the same address, so the app and the API share one origin and one sign-in."
          />
          <pre className="code">
            <span className="c"># the store server (API + this app)</span>
            {"\n"}python -m server.serve --host 0.0.0.0{"\n\n"}
            <span className="c"># working on the app itself</span>
            {"\n"}cd web{"\n"}npm install{"\n"}npm run dev        <span className="c"># http://localhost:3000</span>
            {"\n"}npm run build      <span className="c"># static site in out/</span>
          </pre>
        </section>

        <section aria-labelledby="settings" className="reveal">
          <SectionHead
            id="settings"
            eyebrow="Settings an admin can change"
            title={
              <>
                Defaults are <em>starting</em> points.
              </>
            }
          />
          <div className="mt-6 overflow-x-auto rounded-2xl border border-border bg-surface">
            <table className="table-plain min-w-[620px]">
              <thead>
                <tr>
                  <th>Setting</th>
                  <th>Default</th>
                  <th>Why it exists</th>
                </tr>
              </thead>
              <tbody>
                {SETTINGS.map(([a, b, c]) => (
                  <tr key={a}>
                    <td className="font-medium !text-foreground">{a}</td>
                    <td className="font-mono text-xs">{b}</td>
                    <td>{c}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </>
  );
}
