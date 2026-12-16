import type { Metadata } from "next";
import { Suspense } from "react";

import { PosView } from "./PosView";

export const metadata: Metadata = { title: "POS terminals" };

export default function Page() {
  return (
    <Suspense>
      <PosView />
    </Suspense>
  );
}
