import type { Metadata } from "next";
import { Suspense } from "react";

import { HealthView } from "./HealthView";

export const metadata: Metadata = { title: "System health" };

export default function Page() {
  return (
    <Suspense>
      <HealthView />
    </Suspense>
  );
}
