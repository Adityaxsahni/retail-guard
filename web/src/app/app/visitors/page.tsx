import type { Metadata } from "next";
import { Suspense } from "react";

import { VisitorsView } from "./VisitorsView";

export const metadata: Metadata = { title: "Visitors" };

export default function Page() {
  return (
    <Suspense>
      <VisitorsView />
    </Suspense>
  );
}
