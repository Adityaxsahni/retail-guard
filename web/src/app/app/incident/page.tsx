import type { Metadata } from "next";
import { Suspense } from "react";

import { IncidentView } from "./IncidentView";

export const metadata: Metadata = { title: "Incident" };

export default function Page() {
  return (
    <Suspense>
      <IncidentView />
    </Suspense>
  );
}
