import type { Metadata } from "next";

import { LEGAL_UPDATED } from "@/lib/site";

export const metadata: Metadata = {
  title: "Privacy and DPDP",
  description: "How Retail Guard handles video and shopper data: heads blurred at the edge, no face recognition, pass codes instead of names, human review of every alert, deletion after 30 days.",
};

const STORED = [
  ["Live video", "No. The last 5 seconds are kept in memory only", "Seconds"],
  ["Evidence clip (heads blurred)", "Yes, only when an alert fires", "30 days after the incident closes"],
  ["Body keypoints", "Inside the incident's details", "Same as the clip"],
  ["Pass code, cart, bill", "Yes", "The store's normal billing records"],
  ["Name, phone", "No, unless opted in with consent", "Until the customer asks to delete"],
  ["Face images or embeddings", "Never", ""],
  ["Staff actions", "Yes, in the audit log", "For accountability"],
];

export default function PrivacyPage() {
  return (
    <article className="mx-auto max-w-3xl px-4 py-14 sm:px-6">
      <header className="border-b border-border pb-6">
        <p className="eyebrow">Privacy · DPDP Act 2023</p>
        <h1 className="display mt-2 text-5xl sm:text-6xl">
          The system flags. A <em>person</em> decides.
        </h1>
        <p className="mt-3 text-ink-soft">
          Retail Guard is built so a store can use it without collecting faces or names, and so no one is treated as a suspect by a
          machine alone.
        </p>
        <p className="meta mt-2">last updated · {LEGAL_UPDATED}</p>
      </header>

      <div className="legal">
        <h2>Five rules the code enforces</h2>
        <ol className="mt-4 space-y-4">
          {[
            ["No faces.", "Heads are blurred on the edge box before a frame is buffered, streamed or saved. There is no face recognition, no face embeddings and no watch list."],
            ["No names by default.", "A shopper is known only by the pass code they scan. The name and phone columns stay empty unless the store turns on ALLOW_CUSTOMER_PII and the customer agrees."],
            ["A person decides.", "An alert is a request for review. Only a signed-in supervisor can resolve an incident or release a hold."],
            ["Holds are narrow.", "Only one till, only for that customer, only while an incident is open. No doors, no bans, no calls to the police."],
            ["Short retention.", "Clips of closed incidents are deleted after 30 days (configurable). Live frames are kept in memory for seconds."],
          ].map(([t, d], i) => (
            <li key={t} className="flex gap-4 rounded-2xl border border-border bg-surface p-4 !mt-3">
              <span className="font-mono text-sm text-accent">0{i + 1}</span>
              <p className="!mt-0">
                <strong>{t}</strong> {d}
              </p>
            </li>
          ))}
        </ol>

        <h2>What is stored</h2>
        <div className="mt-4 overflow-x-auto rounded-2xl border border-border bg-surface">
          <table className="table-plain min-w-[560px]">
            <thead>
              <tr>
                <th>Data</th>
                <th>Stored?</th>
                <th>For how long</th>
              </tr>
            </thead>
            <tbody>
              {STORED.map(([a, b, c]) => (
                <tr key={a}>
                  <td className="font-medium !text-foreground">{a}</td>
                  <td>{b}</td>
                  <td>{c}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <h2>How this lines up with the DPDP Act</h2>
        <ul>
          <li>
            <strong>Notice and consent:</strong> signs at the entrance; personal details only with opt-in.
          </li>
          <li>
            <strong>Purpose limitation:</strong> video is analysed only for movement linked to loss prevention.
          </li>
          <li>
            <strong>Data minimisation:</strong> pass codes, not identities; blurred heads; short clips.
          </li>
          <li>
            <strong>Storage limitation:</strong> clips of closed incidents are deleted automatically.
          </li>
          <li>
            <strong>Accountability:</strong> every decision and override is logged with who and why.
          </li>
        </ul>
        <p>This is a student project&apos;s design summary, not legal advice. A store should check its own obligations.</p>

        <h2>Fair treatment</h2>
        <p>
          Alert text never accuses: it says &quot;may have&quot; and asks staff to watch the clip. The cashier&apos;s hold screen does not
          say why. Staff training should stress that an alert is not proof, and the dashboard shows how often alerts turn out to be
          false alarms.
        </p>

        <h2>This website and the staff app</h2>
        <p>
          The website sets no cookies and loads no trackers or third-party fonts. The staff app keeps your sign-in token in this
          browser&apos;s local storage and talks only to your store&apos;s Retail Guard server. Sign-in tokens expire after a
          shift (12 hours) and every staff action is written to the store&apos;s audit log.
        </p>
      </div>
    </article>
  );
}
