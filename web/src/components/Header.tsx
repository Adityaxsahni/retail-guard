"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useState } from "react";

import { CloseIcon, Logo, MenuIcon } from "./icons";

export const NAV = [
  { href: "/", label: "Home" },
  { href: "/features/", label: "Features" },
  { href: "/how-it-works/", label: "How it works" },
  { href: "/results/", label: "Results" },
  { href: "/setup/", label: "Setup" },
  { href: "/privacy/", label: "Privacy" },
  { href: "/about/", label: "About" },
];

const norm = (p: string) => (p.endsWith("/") ? p : `${p}/`);

export function Header() {
  const pathname = norm(usePathname() || "/");
  const [menuFor, setMenuFor] = useState<string | null>(null); // open on this path only
  const menuOpen = menuFor === pathname;
  const current = (href: string) => norm(href) === pathname;

  const linkClass = (href: string) =>
    `rounded-full px-3.5 py-1.5 text-sm transition ${current(href) ? "bg-foreground text-background" : "text-ink-soft hover:bg-chip"}`;

  const actions = (
    <>
      <Link href="/app/live/" className="rounded-full bg-foreground px-5 py-2 text-sm font-medium text-background transition hover:bg-foreground/85">
        Staff sign in
      </Link>
    </>
  );

  return (
    <header className="sticky top-0 z-40 border-b border-border/70 bg-background/85 backdrop-blur-md">
      <div className="mx-auto flex h-16 max-w-6xl items-center justify-between gap-4 px-4 sm:px-6">
        <Link href="/" className="flex items-center gap-2">
          <Logo />
          <span className="display text-2xl">Retail Guard</span>
        </Link>

        <nav aria-label="Main" className="hidden items-center gap-0.5 lg:flex">
          {NAV.map((l) => (
            <Link key={l.href} href={l.href} className={linkClass(l.href)} aria-current={current(l.href) ? "page" : undefined}>
              {l.label}
            </Link>
          ))}
        </nav>
        <div className="hidden items-center gap-2 lg:flex">{actions}</div>

        <button
          type="button"
          className="grid size-11 place-items-center rounded-full border border-foreground/25 lg:hidden"
          aria-expanded={menuOpen}
          aria-controls="mobile-menu"
          aria-label={menuOpen ? "Close menu" : "Open menu"}
          onClick={() => setMenuFor(menuOpen ? null : pathname)}
        >
          {menuOpen ? <CloseIcon /> : <MenuIcon />}
        </button>
      </div>

      {menuOpen && (
        <div id="mobile-menu" className="animate-rise border-t border-border bg-background px-4 pb-6 pt-2 lg:hidden">
          <nav aria-label="Mobile" className="flex flex-col">
            {NAV.map((l) => (
              <Link
                key={l.href}
                href={l.href}
                onClick={() => setMenuFor(null)}
                aria-current={current(l.href) ? "page" : undefined}
                className={`display rounded-lg px-2 py-2 text-3xl hover:text-accent ${current(l.href) ? "text-accent" : ""}`}
              >
                {l.label}
              </Link>
            ))}
          </nav>
          <div className="mt-3 flex flex-wrap items-center gap-2">{actions}</div>
        </div>
      )}
    </header>
  );
}
