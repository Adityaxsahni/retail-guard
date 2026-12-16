import type { Metadata } from "next";
import { Suspense } from "react";

import { IncidentsView } from "./IncidentsView";

export const metadata: Metadata = { title: "Incidents" };

export default function Page() {
  return (
    <Suspense>
      <IncidentsView />
    </Suspense>
  );
}
