import type { Metadata } from "next";

import { AppShell } from "@/components/AppShell";
import { SessionProvider } from "@/lib/session";

// Staff app pages: kept out of search engines, framed like a phone app on small screens.
export const metadata: Metadata = { title: "Staff app", robots: { index: false, follow: false } };

export default function StaffLayout({ children }: { children: React.ReactNode }) {
  return (
    <SessionProvider>
      <AppShell>{children}</AppShell>
    </SessionProvider>
  );
}
