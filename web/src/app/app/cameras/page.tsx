import type { Metadata } from "next";
import { Suspense } from "react";

import { CamerasView } from "./CamerasView";

export const metadata: Metadata = { title: "Cameras" };

export default function Page() {
  return (
    <Suspense>
      <CamerasView />
    </Suspense>
  );
}
