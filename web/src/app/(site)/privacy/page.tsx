import type { Metadata } from "next";

import { LEGAL_UPDATED } from "@/lib/site";

export const metadata: Metadata = {
  title: "Privacy and DPDP",
  description: "How Retail Guard handles video and shopper data: heads blurred in every frame, optional face recognition with encrypted templates and consent notice, pass codes instead of names, human review of every alert, automatic deletion.",
};

const STORED = [
  ["Live video", "No. The last 5 seconds are kept in memory only", "Seconds"],
  ["Evidence clip (heads blurred)", "Yes, only when an alert fires", "30 days after the incident closes"],
  ["Body keypoints", "Inside the incident's details", "Same as the clip"],
  ["Pass code, cart, bill", "Yes", "The store's normal billing records"],
  ["Name, phone", "No, unless opted in with consent", "Until the customer asks to delete"],
  ["Face pictures", "Never", ""],
  ["Face template (128 numbers, encrypted)", "Only when face recognition is on, one per visitor", "30 days after the last visit (watchlist: 180)"],
  ["Face sightings (camera, time)", "Only when face recognition is on", "30 days"],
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
          Retail Guard can recognise returning visitors by face, if the store turns it on. It keeps a coded template, never a
          picture, deletes it on a timer or on request, and never treats anyone as a suspect by a machine alone.
        </p>
        <p className="meta mt-2">last updated · {LEGAL_UPDATED}</p>
      </header>

      <div className="legal">
        <h2>Six rules the code enforces</h2>
        <ol className="mt-4 space-y-4">
          {[
            ["No face pictures.", "Heads are blurred on the edge box before a frame is buffered, streamed or saved. Face recognition, when on, sends only 128 numbers per person to the store server, encrypted at rest."],
            ["Recognition is opt-in for the store.", "It is off until an admin confirms the consent notice is up at every entrance. Profiles are pseudonymous (V-00042), deleted after 30 days without a visit, and erased at once when a customer asks."],
            ["No names by default.", "A shopper is known only by the pass code they scan. The name and phone columns stay empty unless the store turns on ALLOW_CUSTOMER_PII and the customer agrees."],
            ["A person decides.", "An alert is a request for review. Only a signed-in supervisor can resolve an incident or release a hold. A watchlist match only shows a notice; it never holds a till or blocks anyone."],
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
            <strong>Notice and consent:</strong> face recognition stays off until the store confirms its notice is up. A sign is notice;
            the Act asks for consent by a clear affirmative action, so a store should recognise only shoppers who opted in (for example
            when they take a store pass) or take legal advice first. Personal details only with opt-in.
          </li>
          <li>
            <strong>Biometric data:</strong> face templates are encrypted, seen only by supervisors and admins, every view is logged,
            and they are deleted automatically or on request (right to erasure).
          </li>
          <li>
            <strong>Purpose limitation:</strong> video is analysed only for movement linked to loss prevention.
          </li>
          <li>
            <strong>Data minimisation:</strong> pass codes, not names; templates, not pictures; blurred heads; short clips.
          </li>
          <li>
            <strong>Storage limitation:</strong> clips of closed incidents and visitor profiles are deleted automatically.
          </li>
          <li>
            <strong>Accountability:</strong> every decision and override is logged with who and why.
          </li>
        </ul>
        <p>This is a student project&apos;s design summary, not legal advice. A store should check its own obligations.</p>

        <h2>Fair treatment</h2>
        <p>
          Alert text never accuses: it says &quot;may have&quot; and asks staff to watch the clip. The cashier&apos;s hold screen does not
          say why. Face matches can be wrong, and are less accurate for some faces and for covered faces, so a watchlist notice
          says &quot;look first&quot; and is never proof. Staff training should stress that an alert is not proof, and the dashboard shows how often alerts turn out to be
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
