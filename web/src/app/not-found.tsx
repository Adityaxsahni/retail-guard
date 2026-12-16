import Link from "next/link";

import { Footer } from "@/components/Footer";
import { Header } from "@/components/Header";
import { HatchTile } from "@/components/ui";

export default function NotFound() {
  return (
    <>
      <Header />
      <main id="main" className="mx-auto w-full max-w-3xl flex-1 px-4 py-20 text-center sm:px-6">
        <HatchTile caption="nothing on this camera" className="mx-auto h-40 max-w-sm rounded-2xl" />
        <p className="eyebrow mt-8">404 · page not found</p>
        <h1 className="display mt-3 text-6xl">
          This aisle is <em>empty</em>.
        </h1>
        <p className="mt-4 text-ink-soft">The link may be old. Try the home page or the staff app.</p>
        <div className="mt-8 flex justify-center gap-3">
          <Link href="/" className="rounded-full bg-foreground px-6 py-3 text-sm font-medium text-background">
            Home
          </Link>
          <Link href="/app/live/" className="rounded-full border border-foreground/25 px-6 py-3 text-sm font-medium">
            Staff app
          </Link>
        </div>
      </main>
      <Footer />
    </>
  );
}
