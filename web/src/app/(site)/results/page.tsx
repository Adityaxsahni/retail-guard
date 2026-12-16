import type { Metadata } from "next";

import { Alert, InfoGrid, PageHead, ProgressBar, SectionHead } from "@/components/ui";
import { RESULTS_DATE } from "@/lib/site";

export const metadata: Metadata = {
  title: "Results",
  description: "Accuracy, false alarm rate and speed of hand-written rules, a random forest, an LSTM and ST-GCN on keypoint windows, with honest caveats about synthetic data.",
};

const CLEAN = [
  { m: "Hand-written rules", sub: "2 thresholds", acc: 67.1, f1: "0.671", fa: 16.3, rec: "50.7%", lat: "0.11 ms", p: "2" },
  { m: "Random forest", sub: "40 motion features", acc: 95.8, f1: "0.958", fa: 7.3, rec: "94.7%", lat: "13.61 ms", p: "125,680" },
  { m: "LSTM", sub: "2 × 96, keypoints", acc: 94.3, f1: "0.943", fa: 9.0, rec: "92.3%", lat: "0.53 ms", p: "132,003" },
  { m: "ST-GCN", sub: "COCO-17 graph, 6 blocks", acc: 98.6, f1: "0.986", fa: 3.7, rec: "99.3%", lat: "3.89 ms", p: "502,683", best: true },
];

const NOISY = [
  { m: "Hand-written rules", acc: 36.4, fa: 98.0 },
  { m: "Random forest", acc: 87.4, fa: 28.3 },
  { m: "LSTM", acc: 90.6, fa: 17.7 },
  { m: "ST-GCN", acc: 96.3, fa: 6.7, best: true },
];

export default function ResultsPage() {
  return (
    <>
      <PageHead
        eyebrow={`Results · measured ${RESULTS_DATE}`}
        title={
          <>
            What we measured, and what we <em>haven&apos;t</em> yet.
          </>
        }
        lead="The course asks for a comparison of classical methods with deep learning. Here it is, with the caveat that matters most stated first."
      />

      <div className="mx-auto max-w-6xl space-y-20 px-4 sm:px-6">
        <Alert tone="warning">
          <strong>These numbers are on synthetic stick-figure poses, not real shop footage.</strong> No public dataset of retail
          skeletons with concealment labels exists. They show that the pipeline and models work; they say nothing yet about accuracy in
          a real store. Real clips recorded with consent are the next step.
        </Alert>

        <section aria-labelledby="clean" className="reveal">
          <SectionHead
            id="clean"
            eyebrow="Action recognition on keypoints"
            title={
              <>
                Classical vs <em>deep</em>, side by side.
              </>
            }
            lead="3,600 training windows of 30 frames (2 s at 15 fps) and 900 test windows. Classes: normal, concealment, damage. CPU only, 3 threads, batch 1."
          />
          <div className="mt-6 overflow-x-auto rounded-2xl border border-border bg-surface">
            <table className="table-plain min-w-[760px]">
              <thead>
                <tr>
                  <th>Method</th>
                  <th className="num">Accuracy</th>
                  <th className="num">Macro F1</th>
                  <th className="num">False alarms</th>
                  <th className="num">Concealment recall</th>
                  <th className="num">Latency / window</th>
                  <th className="num">Parameters</th>
                </tr>
              </thead>
              <tbody>
                {CLEAN.map((r) => (
                  <tr key={r.m} className={r.best ? "best" : ""}>
                    <td>
                      {r.m}
                      <span className="meta block">{r.sub}</span>
                    </td>
                    <td className="num">{r.acc}%</td>
                    <td className="num">{r.f1}</td>
                    <td className="num">{r.fa}%</td>
                    <td className="num">{r.rec}</td>
                    <td className="num">{r.lat}</td>
                    <td className="num">{r.p}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section aria-labelledby="noisy" className="reveal grid gap-10 lg:grid-cols-[1fr_1.2fr]">
          <SectionHead
            id="noisy"
            eyebrow="With noisy keypoints"
            title={
              <>
                Closer to real <em>CCTV</em>.
              </>
            }
            lead="The same test set with 3× keypoint noise and 4× missing joints, closer to what YOLOv8-pose gives on store cameras. False alarm rate is the share of normal windows called concealment or damage. Each one would hold a customer's checkout until staff look, so it matters more here than accuracy."
          />
          <ul className="space-y-3">
            {NOISY.map((r) => (
              <li key={r.m} className={`rounded-2xl bg-surface p-4 ${r.best ? "border-[1.5px] border-foreground" : "border border-border"}`}>
                <div className="flex items-baseline justify-between gap-3">
                  <h3 className="display text-2xl">{r.m}</h3>
                  <span className="meta">accuracy {r.acc}%</span>
                </div>
                <div className="mt-3 grid gap-2">
                  <div className="flex items-center gap-3">
                    <span className="label-mono w-24 shrink-0">accuracy</span>
                    <ProgressBar value={r.acc} tone="ink" />
                  </div>
                  <div className="flex items-center gap-3">
                    <span className="label-mono w-24 shrink-0">false alarms</span>
                    <ProgressBar value={r.fa} />
                    <span className="font-mono text-xs">{r.fa}%</span>
                  </div>
                </div>
              </li>
            ))}
          </ul>
        </section>

        <section aria-labelledby="real" className="reveal">
          <SectionHead
            id="real"
            eyebrow="On a real video"
            title={
              <>
                People walking, <em>no</em> theft.
              </>
            }
            lead="OpenCV's public pedestrian test video, on a laptop CPU. Any alert on this video is a false alarm by definition. Gating on person size and visible joints cut false alarms from 19 to 3."
          />
          <InfoGrid
            columns={4}
            className="mt-6"
            items={[
              { label: "Speed", value: "6.6 FPS" },
              { label: "Frame width", value: "960 px" },
              { label: "Length", value: "About 80 s" },
              { label: "False alarms", value: "3 (19 without gating)", tone: "accent" },
            ]}
          />
        </section>

        <section aria-labelledby="v1" className="reveal grid gap-6 md:grid-cols-2">
          <div className="rounded-2xl border border-border bg-surface p-6">
            <p className="eyebrow">Classical CV baseline (v1)</p>
            <h2 id="v1" className="display mt-2 text-3xl">
              Background subtraction, edges, <em>HOG</em>.
            </h2>
            <p className="mt-2 text-sm leading-relaxed text-ink-soft">
              Before pose models, Step 3 built a classical baseline for CV Units 3 to 5. It is kept in the code (cv/) and in the project
              report for the course comparison.
            </p>
          </div>
          <div className="rounded-2xl border border-dashed border-faint p-6">
            <p className="eyebrow">Not measured yet</p>
            <ul className="mt-3 space-y-2 text-sm text-ink-soft">
              <li>Accuracy on real, consented clips of normal buying, pick-and-put-back and hide-in-bag.</li>
              <li>False alarms per hour in a working store.</li>
              <li>How often staff agree with the alert after watching the clip. The app records this as the false-alarm rate once incidents are resolved.</li>
            </ul>
          </div>
        </section>
      </div>
    </>
  );
}
