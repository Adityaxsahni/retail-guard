import type { Metadata } from "next";

import { Chip, PageHead, SectionHead } from "@/components/ui";

import { ContactForm } from "./ContactForm";

export const metadata: Metadata = {
  title: "About",
  description: "Who built Retail Guard (DrishtiCart), the courses it was built for, the eight-week plan, frequently asked questions and how to get in touch.",
};

const PLAN = [
  ["1", "Setup and data", "Kaggle shoplifting set, UCF-Crime, grocery product images, own clips", ""],
  ["2", "Classical baseline", "Background subtraction, edges, HOG people detection", "CV Units 3 to 5"],
  ["2 to 3", "Deep detection", "YOLOv8 detection and ByteTrack tracking", "CV"],
  ["3 to 4", "Action recognition", "Pose keypoints, then LSTM and ST-GCN", "CV"],
  ["5", "Virtual cart", "Cart vs bill comparison in PostgreSQL", ""],
  ["6", "NLP", "NER and fuzzy product matching, alert text, plain-language search", "NLP Units 2 and 6"],
  ["7", "Web app and POS", "FastAPI, dashboard, staff app, POS hold", ""],
  ["8", "Testing and report", "Comparison table, report, demo", ""],
];

const FAQ = [
  ["Does it recognise faces?", "Only if the store turns it on after putting up the consent notice. It then keeps a coded, encrypted face template per visitor (never a picture), deletes it 30 days after the last visit or when the customer asks, and a match only informs staff. Frames and clips keep heads blurred."],
  ["Can it stop a customer from leaving?", "No. It can hold one till's checkout for one customer until a supervisor reviews a clip. It never controls doors or calls anyone."],
  ["What if the alert is wrong?", "The supervisor clears it as a false alarm and the hold is released at once. The false-alarm rate is shown on the dashboard so the store can raise the threshold."],
  ["What if the internet or the server goes down?", "Everything runs inside the store, so the internet is not needed. If the till cannot reach the store server, the store chooses fail-open (bill normally) or fail-closed (ask a supervisor)."],
  ["Does it work with any billing software?", "The billing app needs to make one HTTP call before billing, or run the small Python interlock. A console till is included for testing without billing software."],
  ["Is it accurate?", "Not proven yet in a real shop. The results page shows what is measured and what is not."],
  ["Is there a phone app?", "Yes. The staff app is part of this website: open it on a phone and choose Add to Home Screen. It opens full screen with a bottom tab bar, like any app."],
];

const TECH = ["Python", "OpenCV", "PyTorch", "YOLOv8-pose", "ByteTrack", "ST-GCN", "FastAPI", "Redis", "PostgreSQL", "Alembic", "Next.js", "Tailwind CSS", "MkDocs"];

export default function AboutPage() {
  return (
    <>
      <PageHead
        eyebrow="About"
        title={
          <>
            A student project for <em>small</em> Indian stores.
          </>
        }
        lead="Retail Guard (first called DrishtiCart) is a B.Tech CSE (AI) 7th semester project that brings together two courses: Natural Language Processing (151701) and Image Processing and Computer Vision (157705)."
      />

      <div className="mx-auto max-w-6xl space-y-20 px-4 sm:px-6">
        <section aria-labelledby="plan" className="reveal">
          <SectionHead
            id="plan"
            eyebrow="How it was built"
            title={
              <>
                Eight weeks, <em>nine</em> steps.
              </>
            }
          />
          <ol className="mt-8 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {PLAN.map(([w, t, d, c], i) => (
              <li key={t} className={`rounded-2xl bg-surface p-4 ${i === 6 ? "border-[1.5px] border-foreground" : "border border-border"}`}>
                <p className="label-mono">week {w}</p>
                <h3 className="display mt-1 text-2xl">{t}</h3>
                <p className="mt-1 text-sm text-ink-soft">{d}</p>
                {c && (
                  <Chip tone="tag" className="mt-3">
                    {c}
                  </Chip>
                )}
              </li>
            ))}
          </ol>
        </section>

        <section aria-labelledby="tech" className="reveal">
          <SectionHead
            id="tech"
            eyebrow="Technology"
            title={
              <>
                Open tools, <em>end to end</em>.
              </>
            }
          />
          <div className="mt-6 flex flex-wrap gap-2">
            {TECH.map((t) => (
              <Chip key={t}>{t}</Chip>
            ))}
          </div>
        </section>

        <section id="faq" aria-labelledby="faq-h" className="reveal scroll-mt-24">
          <SectionHead
            id="faq-h"
            eyebrow="Questions"
            title={
              <>
                Things people <em>ask</em>.
              </>
            }
          />
          <div className="mt-6 divide-y divide-border rounded-2xl border border-border bg-surface">
            {FAQ.map(([q, a]) => (
              <details key={q} className="group px-5">
                <summary className="flex min-h-14 cursor-pointer list-none items-center justify-between gap-4 py-4">
                  <span className="display text-2xl group-open:text-accent">{q}</span>
                  <span aria-hidden className="grid size-8 shrink-0 place-items-center rounded-full border border-foreground/25 font-mono transition group-open:rotate-45">
                    +
                  </span>
                </summary>
                <p className="pb-5 text-sm leading-relaxed text-ink-soft">{a}</p>
              </details>
            ))}
          </div>
        </section>

        <section id="contact" aria-labelledby="contact-h" className="reveal grid scroll-mt-24 gap-10 lg:grid-cols-2">
          <SectionHead
            id="contact-h"
            eyebrow="Contact"
            title={
              <>
                Interested in a <em>shop trial</em>?
              </>
            }
            lead="Write to us. The form opens your email app with the message filled in; nothing is sent from this website."
          />
          <ContactForm />
        </section>
      </div>
    </>
  );
}
