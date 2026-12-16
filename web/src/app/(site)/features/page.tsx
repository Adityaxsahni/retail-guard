import type { Metadata } from "next";
import Link from "next/link";

import { ArrowRightIcon, DatabaseIcon, EyeOffIcon, PersonIcon, SkeletonFigure } from "@/components/icons";
import { Chip, HatchTile, InfoGrid, PageHead, SectionHead } from "@/components/ui";

export const metadata: Metadata = {
  title: "Features",
  description: "Pose-based concealment and damage detection, evidence clips, virtual carts, POS hold pending staff review, alerts in English, Hindi and Hinglish, plain-language search and camera health.",
};

const CART = [
  { item: "Maggi 2-Minute Noodles 70g", cart: 2, scanned: 2 },
  { item: "USB-C cable 1m", cart: 1, scanned: 0 },
  { item: "Printed silk scarf", cart: 1, scanned: 1 },
];

const ALERTS = [
  { lang: "English", text: "Customer C-1003 may have hidden an item (pocket or bag) on floor 1, Electronics at 5:42 pm (model confidence 91%). Their checkout is on HOLD until staff review the clip. Please review the 10-second clip before deciding." },
  { lang: "हिंदी", text: "शाम 5:42 बजे, फ़्लोर 1, Electronics में ग्राहक C-1003 ने शायद कोई सामान छुपाया (जेब या बैग में) (भरोसा 91%)। स्टाफ के फ़ैसले तक बिलिंग होल्ड पर है। कृपया फ़ैसले से पहले 10 सेकंड की क्लिप देखें।", hi: true },
  { lang: "Hinglish", text: "5:42 pm par floor 1, Electronics mein Customer C-1003 ne shayad koi item chhupaya (jeb ya bag mein) (confidence 91%). Staff decision tak billing HOLD par hai. Decide karne se pehle 10 second ki clip zaroor dekhein." },
];

export default function FeaturesPage() {
  return (
    <>
      <PageHead
        eyebrow="Features"
        title={
          <>
            Everything it does, and what it <em>won&apos;t</em>.
          </>
        }
        lead="Each feature maps to code in the project. Where a value is a starting guess that needs tuning in a real shop, this page says so."
      >
        <nav aria-label="On this page" className="animate-rise mt-6 flex flex-wrap gap-2 [animation-delay:180ms]">
          {[
            ["#detect", "Detection"],
            ["#clip", "Evidence clip"],
            ["#cart", "Virtual cart"],
            ["#pos", "POS hold"],
            ["#nlp", "Alert text"],
            ["#search", "Search"],
            ["#health", "Health"],
            ["#not", "What it won't do"],
          ].map(([href, label]) => (
            <a key={href} href={href} className="rounded-full border border-foreground/20 px-3.5 py-1.5 text-sm text-ink-soft hover:border-foreground">
              {label}
            </a>
          ))}
        </nav>
      </PageHead>

      <div className="mx-auto max-w-6xl space-y-24 px-4 sm:px-6">
        <section id="detect" aria-labelledby="detect-h" className="reveal grid scroll-mt-24 items-center gap-10 lg:grid-cols-2">
          <div>
            <SectionHead
              id="detect-h"
              eyebrow="01 · Detection"
              title={
                <>
                  It reads <em>movement</em>, then faces if you allow it.
                </>
              }
              lead="YOLOv8-pose finds 17 body points per person, YOLOv8 finds products and bags and who holds them, ByteTrack keeps a temporary ID across frames, and an ST-GCN (a spatial temporal graph network) reads the skeleton as a graph over 30 frames, two seconds of video. With face recognition on, OpenCV YuNet and SFace add a visitor code."
            />
            <div className="mt-5 flex flex-wrap gap-2">
              <Chip tone="accent">concealment</Chip>
              <Chip tone="accent">damage</Chip>
              <Chip tone="tag">normal</Chip>
            </div>
            <InfoGrid
              className="mt-5"
              items={[
                { label: "Concealment threshold", value: "0.70 (guess)" },
                { label: "Damage threshold", value: "0.75 (guess)" },
                { label: "Must agree", value: "2 of last 3 windows" },
                { label: "Cool-down", value: "30 s per person" },
              ]}
            />
            <p className="meta mt-3">small or far-away people with too few visible joints are skipped to cut false alarms</p>
          </div>
          <HatchTile caption="what the model sees: 17 points, head blurred" className="grid min-h-80 place-items-center rounded-3xl">
            <div className="flex items-end gap-8">
              <div className="text-center">
                <SkeletonFigure className="mx-auto h-40 w-32" />
                <span className="tile-caption">normal · 0.08</span>
              </div>
              <div className="text-center">
                <SkeletonFigure reach className="mx-auto h-44 w-36" />
                <span className="tile-caption !text-accent">concealment · 0.91</span>
              </div>
            </div>
          </HatchTile>
        </section>

        <section id="clip" aria-labelledby="clip-h" className="reveal scroll-mt-24">
          <SectionHead
            id="clip-h"
            eyebrow="02 · Evidence clip"
            title={
              <>
                Ten seconds of <em>context</em>.
              </>
            }
            lead="A ring buffer always holds the last five seconds. When an alert fires, the worker records five more, writes one clip and uploads it with the incident."
          />
          <InfoGrid
            columns={4}
            className="mt-6"
            items={[
              { label: "Length", value: "10 s" },
              { label: "Before event", value: "5 s" },
              { label: "After event", value: "5 s" },
              { label: "Heads", value: "Blurred", dot: true },
            ]}
          />
          <p className="mt-4 max-w-2xl text-sm leading-relaxed text-ink-soft">
            Clips are H.264 so they play in any browser and on any phone, carry a SHA-256 hash so nobody can quietly edit them, and are
            deleted 30 days after the incident closes. Viewing a clip is written to the audit log.
          </p>
        </section>

        <section id="cart" aria-labelledby="cart-h" className="reveal grid scroll-mt-24 gap-10 lg:grid-cols-[1fr_1.1fr]">
          <SectionHead
            id="cart-h"
            eyebrow="03 · Virtual cart"
            title={
              <>
                What the camera saw, against <em>the bill</em>.
              </>
            }
            lead="Picks and put-backs seen on camera go into the cart of the pass code that was scanned at the entrance. At billing, the cart is compared with the scanned lines. Camera labels are matched to billing names with NER and fuzzy matching, so &quot;usb c cabel&quot; still finds &quot;USB-C cable 1m&quot;."
          />
          <div className="overflow-hidden rounded-2xl border border-border bg-surface">
            <table className="table-plain">
              <thead>
                <tr>
                  <th>Item seen on camera</th>
                  <th className="num">Cart</th>
                  <th className="num">Scanned</th>
                  <th>Result</th>
                </tr>
              </thead>
              <tbody>
                {CART.map((r) => (
                  <tr key={r.item}>
                    <td className={r.cart !== r.scanned ? "font-semibold !text-foreground" : ""}>{r.item}</td>
                    <td className="num">{r.cart}</td>
                    <td className="num">{r.scanned}</td>
                    <td>{r.cart === r.scanned ? <Chip tone="success">match</Chip> : <Chip tone="danger">not scanned</Chip>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="meta border-t border-border px-4 py-3">example from a store&apos;s product list · unscanned items never hold the till on their own</p>
          </div>
        </section>

        <section id="pos" aria-labelledby="pos-h" className="reveal scroll-mt-24">
          <div className="grid overflow-hidden rounded-3xl border border-border bg-surface lg:grid-cols-2">
            <div className="p-6 sm:p-8">
              <SectionHead
                id="pos-h"
                eyebrow="04 · POS hold"
                title={
                  <>
                    Hold pending <em>staff review</em>.
                  </>
                }
              />
              <p className="mt-3 text-sm leading-relaxed text-ink-soft">A till is held only when all three are true:</p>
              <ol className="mt-3 space-y-2 text-sm">
                {["The customer is known by the pass code they scanned.", "They have an open concealment or damage incident.", "Their pass is scanned at that till."].map((t, i) => (
                  <li key={t} className="flex gap-3">
                    <span className="font-mono text-accent">0{i + 1}</span>
                    <span className="text-ink-soft">{t}</span>
                  </li>
                ))}
              </ol>
              <ul className="mt-5 flex flex-wrap gap-2">
                <Chip tone="tag">customer is never told</Chip>
                <Chip tone="tag">cashier cannot release</Chip>
                <Chip tone="tag">supervisor override needs a reason</Chip>
              </ul>
            </div>
            <div className="grid-paper grid place-items-center p-6 sm:p-8">
              <div className="w-full max-w-xs rounded-2xl border-[1.5px] border-foreground bg-surface p-5 shadow-card-lg">
                <p className="label-mono">Counter 1 · POS-1</p>
                <p className="display mt-2 text-3xl">
                  On <em>hold</em>
                </p>
                <p className="mt-1 text-sm text-ink-soft">Please wait for a supervisor. Billing will continue after review.</p>
                <div className="mt-4 flex items-center gap-2 rounded-xl bg-warning-soft px-3 py-2 text-xs text-warning">
                  <span aria-hidden className="pin size-2 rounded-full bg-accent" /> Supervisor notified · 0:42
                </div>
              </div>
            </div>
          </div>
        </section>

        <section id="nlp" aria-labelledby="nlp-h" className="reveal scroll-mt-24">
          <SectionHead
            id="nlp-h"
            eyebrow="05 · Alert text (NLP)"
            title={
              <>
                Written like a <em>colleague</em> would.
              </>
            }
            lead="Alert text is generated from the incident: who (by pass code), where, when, how sure, and whether the till is held. The wording never accuses: it says &quot;may have&quot; and asks staff to watch the clip."
          />
          <ul className="mt-6 grid gap-3 lg:grid-cols-3">
            {ALERTS.map((a) => (
              <li key={a.lang} className="rounded-2xl border border-border bg-surface p-5">
                <p className="label-mono">{a.lang}</p>
                <p lang={a.hi ? "hi" : undefined} className="mt-2 text-sm leading-relaxed text-ink-soft">
                  {a.text}
                </p>
              </li>
            ))}
          </ul>
        </section>

        <section id="search" aria-labelledby="search-h" className="reveal scroll-mt-24">
          <SectionHead
            id="search-h"
            eyebrow="06 · Plain-language search"
            title={
              <>
                Ask the day a <em>question</em>.
              </>
            }
            lead="The search box understands time words, behaviours, floors, sections, statuses and pass codes, in English and Hinglish, with spelling correction. It tells you how it read your question."
          />
          <div className="mt-6 rounded-2xl border border-border bg-surface p-5">
            <div className="flex flex-wrap gap-2">
              {["open concealment alerts on floor 1 today", "kitne damage alerts kal", "escalated incidents last 7 days", "customer C-1003"].map((q) => (
                <Chip key={q}>{q}</Chip>
              ))}
            </div>
            <div className="mt-4 rounded-xl bg-surface-2 p-4">
              <p className="display text-2xl">2 open concealment incidents (today).</p>
              <p className="meta mt-1">I read this as: status open, behaviour concealment, floor 1, today</p>
            </div>
          </div>
        </section>

        <section id="health" aria-labelledby="health-h" className="reveal scroll-mt-24">
          <SectionHead
            id="health-h"
            eyebrow="07 · System health"
            title={
              <>
                Know when a camera goes <em>dark</em>.
              </>
            }
            lead="One page shows database and Redis latency, each edge box's heartbeat, every camera's FPS and people count, open live connections and clip storage."
          />
          <InfoGrid
            columns={4}
            className="mt-6"
            items={[
              { label: "Database", value: "PostgreSQL · 1.4 ms" },
              { label: "Redis", value: "0.4 ms" },
              { label: "Edge box", value: "edge-01 · online", dot: true },
              { label: "Cameras", value: "4 of 5 online" },
            ]}
          />
          <p className="meta mt-3">example values from a store</p>
        </section>

        <section id="not" aria-labelledby="not-h" className="reveal scroll-mt-24">
          <SectionHead
            id="not-h"
            eyebrow="08 · Limits by design"
            title={
              <>
                What it will <em>never</em> do.
              </>
            }
          />
          <ul className="mt-6 grid gap-3 md:grid-cols-3">
            {[
              { icon: EyeOffIcon, t: "Face recognition, on your terms", d: "Off until your consent notice is up. Encrypted templates, no pictures, 30-day retention, erase on request. Heads stay blurred in every frame." },
              { icon: PersonIcon, t: "No automatic action", d: "It never calls security, locks doors or bans anyone. It holds one till for one review." },
              { icon: DatabaseIcon, t: "No personal data by default", d: "Name and phone stay empty unless the store turns on consent-based storage." },
            ].map(({ icon: Icon, t, d }) => (
              <li key={t} className="rounded-2xl border border-dashed border-faint p-5">
                <Icon className="size-6 text-accent" />
                <h3 className="display mt-3 text-2xl">{t}</h3>
                <p className="mt-1 text-sm leading-relaxed text-ink-soft">{d}</p>
              </li>
            ))}
          </ul>
        </section>

        <div className="flex flex-wrap gap-3">
          <Link href="/app/login/" className="inline-flex items-center gap-2 rounded-full bg-foreground px-7 py-3.5 font-medium text-background hover:bg-foreground/85">
            Open the staff app <ArrowRightIcon className="size-5" />
          </Link>
          <Link href="/results/" className="inline-flex items-center rounded-full border border-foreground/25 px-6 py-3.5 hover:border-foreground">
            See the measured results
          </Link>
        </div>
      </div>
    </>
  );
}
