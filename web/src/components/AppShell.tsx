"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { type ReactNode, useEffect } from "react";

import { useSession } from "@/lib/session";

import { CctvIcon, GaugeIcon, HomeIcon, ListIcon, Logo, PersonIcon, PulseIcon, SignOutIcon, SlidersIcon, TillIcon } from "./icons";
import { Spinner } from "./ui";

const ITEMS = [
  { href: "/app/live/", label: "Live", icon: PulseIcon, tab: true },
  { href: "/app/incidents/", label: "Incidents", icon: ListIcon, tab: true },
  { href: "/app/pos/", label: "POS", icon: TillIcon, tab: true },
  { href: "/app/cameras/", label: "Cameras", icon: CctvIcon, tab: true },
  { href: "/app/visitors/", label: "Visitors", icon: PersonIcon, tab: false },
  { href: "/app/health/", label: "Health", icon: GaugeIcon, tab: false },
  { href: "/app/settings/", label: "Settings", icon: SlidersIcon, tab: true },
];

const norm = (p: string) => (p.endsWith("/") ? p : `${p}/`);

/**
 * The staff app frame. Phones: a slim top bar and a bottom tab bar, like a native app.
 * Laptops and tablets in landscape: a left sidebar with every section.
 */
export function AppShell({ children }: { children: ReactNode }) {
  const pathname = norm(usePathname() || "/app/");
  const router = useRouter();
  const { ready, user, store, signOut } = useSession();
  const isLogin = pathname.startsWith("/app/login/");

  useEffect(() => {
    if (ready && !user && !isLogin) router.replace("/app/login/");
  }, [ready, user, isLogin, router]);

  if (isLogin) return <main id="main" className="flex-1">{children}</main>;

  if (!ready || !user) {
    return (
      <main id="main" className="grid flex-1 place-items-center">
        <p className="meta flex items-center gap-2">
          <Spinner /> opening the staff app…
        </p>
      </main>
    );
  }

  const active = (href: string) => pathname.startsWith(href) || (href === "/app/incidents/" && pathname.startsWith("/app/incident/"));
  const title = ITEMS.find((i) => active(i.href))?.label ?? "Retail Guard";

  return (
    <div className="flex min-h-dvh flex-1">
      {/* Sidebar: lg and up */}
      <aside className="sticky top-0 hidden h-dvh w-64 shrink-0 flex-col border-r border-border bg-background lg:flex">
        <Link href="/" className="flex items-center gap-2 px-5 pb-4 pt-5">
          <Logo />
          <span className="display text-2xl">Retail Guard</span>
        </Link>
        <div className="mx-5 rounded-2xl border border-border bg-surface p-3">
          <p className="label-mono">store</p>
          <p className="mt-0.5 text-sm font-semibold">{store?.name ?? "Your store"}</p>
          <p className="meta">{store ? [store.code, store.city].filter(Boolean).join(" · ").toLowerCase() : "connected"}</p>
        </div>
        <nav aria-label="Staff app" className="mt-4 flex flex-col gap-0.5 px-3">
          {ITEMS.map(({ href, label, icon: Icon }) => (
            <Link
              key={href}
              href={href}
              aria-current={active(href) ? "page" : undefined}
              className={`flex items-center gap-3 rounded-full px-3.5 py-2.5 text-sm transition ${active(href) ? "bg-foreground text-background" : "text-ink-soft hover:bg-chip"}`}
            >
              <Icon className="size-[18px]" />
              {label}
            </Link>
          ))}
        </nav>
        <div className="mt-auto space-y-3 p-5">
          <div className="flex items-center gap-3 rounded-2xl border border-border bg-surface p-3">
            <span className="grid size-9 place-items-center rounded-full bg-chip font-mono text-xs uppercase">{user.username.slice(0, 2)}</span>
            <div className="min-w-0 flex-1">
              <p className="truncate text-sm font-semibold">{user.display_name}</p>
              <p className="label-mono">{user.role.toLowerCase()}</p>
            </div>
            <button type="button" onClick={signOut} aria-label="Sign out" title="Sign out" className="grid size-9 place-items-center rounded-full border border-foreground/25 hover:border-foreground">
              <SignOutIcon className="size-4" />
            </button>
          </div>
          <Link href="/" className="meta flex items-center gap-2 hover:text-foreground">
            <HomeIcon className="size-4" /> back to the website
          </Link>
        </div>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        {/* Top bar: phones and tablets */}
        <header className="sticky top-0 z-30 border-b border-border/70 bg-background/85 backdrop-blur-md lg:hidden">
          <div className="flex h-14 items-center justify-between gap-3 px-4">
            <Link href="/app/live/" className="flex items-center gap-2" aria-label="Retail Guard, live">
              <Logo className="size-7" />
              <span className="display text-2xl">{title}</span>
            </Link>
            <span className="rounded-full bg-chip px-3 py-1 font-mono text-[0.625rem] uppercase tracking-[0.12em] text-ink-soft">
              {user.role.toLowerCase()}
            </span>
          </div>
        </header>

        <main id="main" className="pb-tabbar mx-auto w-full max-w-6xl flex-1 px-4 pt-5 sm:px-6 lg:pt-8">
          {children}
        </main>

        {/* Bottom tab bar: phones and tablets */}
        <nav aria-label="Staff app tabs" className="safe-bottom fixed inset-x-0 bottom-0 z-40 border-t border-border bg-background/95 backdrop-blur-md lg:hidden">
          <ul className="mx-auto grid max-w-xl grid-cols-5">
            {ITEMS.filter((i) => i.tab).map(({ href, label, icon: Icon }) => (
              <li key={href}>
                <Link
                  href={href}
                  aria-current={active(href) ? "page" : undefined}
                  className={`flex min-h-16 flex-col items-center justify-center gap-1 text-[0.6875rem] font-medium ${active(href) ? "text-accent" : "text-muted"}`}
                >
                  <span className={`grid h-7 w-12 place-items-center rounded-full transition ${active(href) ? "bg-foreground text-background" : ""}`}>
                    <Icon className="size-[18px]" />
                  </span>
                  {label}
                </Link>
              </li>
            ))}
          </ul>
        </nav>
      </div>
    </div>
  );
}
