import type { Metadata } from "next";
import { Suspense } from "react";

import { LiveView } from "./LiveView";

export const metadata: Metadata = { title: "Live" };

export default function Page() {
  return (
    <Suspense>
      <LiveView />
    </Suspense>
  );
}
