import Link from "next/link";

import { CONTACT_EMAIL, SITE_NAME } from "@/lib/site";

import { Logo } from "./icons";

const COLUMNS = [
  {
    title: "Product",
    links: [
      { href: "/features/", label: "Features" },
      { href: "/how-it-works/", label: "How it works" },
      { href: "/setup/", label: "Setup and cost" },
      { href: "/app/live/", label: "Staff app" },
    ],
  },
  {
    title: "Evidence",
    links: [
      { href: "/results/", label: "Measured results" },
      { href: "/privacy/", label: "Privacy and DPDP" },
      { href: "/about/#faq", label: "Questions" },
    ],
  },
  {
    title: "Project",
    links: [
      { href: "/about/", label: "About the project" },
      { href: "/about/#contact", label: "Contact" },
    ],
  },
];

export function Footer() {
  return (
    <footer className="mt-24 border-t border-border">
      <div className="mx-auto grid max-w-6xl gap-10 px-4 py-12 sm:px-6 md:grid-cols-[2fr_1fr_1fr_1fr]">
        <div className="max-w-sm">
          <Link href="/" className="flex items-center gap-2">
            <Logo />
            <span className="display text-2xl">{SITE_NAME}</span>
          </Link>
          <p className="mt-3 text-sm text-ink-soft">
            Theft and unscanned-item checks for small stores, on the CCTV they already have. The system flags; a person decides.
          </p>
          <p className="meta mt-3">no face pictures · heads blurred at the camera box</p>
        </div>
        {COLUMNS.map((column) => (
          <div key={column.title}>
            <h2 className="label-mono">{column.title}</h2>
            <ul className="mt-3 space-y-2 text-sm">
              {column.links.map((l) => (
                <li key={l.href}>
                  <Link href={l.href} className="text-ink-soft hover:text-accent">
                    {l.label}
                  </Link>
                </li>
              ))}
            </ul>
          </div>
        ))}
      </div>
      <div className="border-t border-border">
        <div className="mx-auto flex max-w-6xl flex-col gap-2 px-4 py-5 text-xs text-muted sm:flex-row sm:justify-between sm:px-6">
          <p className="font-mono">© 2026 {SITE_NAME} (DrishtiCart) · a B.Tech CSE (AI) student project</p>
          <p>
            Want a shop trial?{" "}
            <a href={`mailto:${CONTACT_EMAIL}`} className="font-semibold text-accent hover:underline">
              Write to us →
            </a>
          </p>
        </div>
      </div>
    </footer>
  );
}
