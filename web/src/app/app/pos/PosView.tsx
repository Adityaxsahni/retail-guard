"use client";

import { AppHead, ErrorNote, LoadingNote, TerminalCard } from "@/components/staff";
import { Alert } from "@/components/ui";
import { usePoll, useSession } from "@/lib/session";

export function PosView() {
  const { can } = useSession();
  const tills = usePoll((b) => b.terminals(), [], 3000);
  const held = tills.data?.filter((t) => t.lock).length ?? 0;

  return (
    <div className="space-y-6">
      <AppHead
        eyebrow="Billing counters"
        title={
          <>
            Tills, and who&apos;s <em>waiting</em>.
          </>
        }
        meta={tills.data ? `${tills.data.length} tills · ${held} on hold pending staff review` : "loading…"}
      />
      <Alert tone="info">
        A till is held only when the customer at it has an open concealment or damage alert. The customer is not told why.{" "}
        {can("SUPERVISOR") ? "You can release a hold with a written reason." : "Only a supervisor can release a hold."}
      </Alert>
      {tills.error && <ErrorNote error={tills.error} onRetry={tills.reload} />}
      {tills.loading && <LoadingNote text="loading tills…" />}
      <ul className="grid gap-4 md:grid-cols-2">
        {tills.data?.map((t) => (
          <li key={t.code}>
            <TerminalCard t={t} onChanged={tills.reload} />
          </li>
        ))}
      </ul>
    </div>
  );
}
