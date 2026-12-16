"use client";

import { type FormEvent, useState } from "react";

import { SearchIcon } from "@/components/icons";
import { AppHead, ErrorNote, IncidentRow, LangSwitch, LoadingNote } from "@/components/staff";
import { Button, Chip, Empty, Input, Spinner } from "@/components/ui";
import { BEHAVIOR_LABEL } from "@/lib/format";
import { usePoll, useSession } from "@/lib/session";
import type { Behavior, IncidentStatus, SearchResult } from "@/lib/types";

const STATUSES: [IncidentStatus | "ALL", string][] = [
  ["ALL", "All"],
  ["OPEN", "Open"],
  ["ESCALATED", "Escalated"],
  ["RESOLVED", "Resolved"],
];
const BEHAVIORS: Behavior[] = ["CONCEALMENT", "DAMAGE", "UNSCANNED"];
const EXAMPLES = ["open concealment alerts today", "kitne damage alerts kal", "escalated incidents last 7 days", "customer C-1003"];

export function IncidentsView() {
  const { backend, lang } = useSession();
  const [status, setStatus] = useState<IncidentStatus | "ALL">("ALL");
  const [behavior, setBehavior] = useState<Behavior | null>(null);
  const [q, setQ] = useState("");
  const [search, setSearch] = useState<SearchResult | null>(null);
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);

  const list = usePoll(
    (b) =>
      b.incidents(
        search
          ? { ids: search.incident_ids }
          : { status: status === "ALL" ? undefined : [status], behavior: behavior ? [behavior] : undefined },
        lang,
      ),
    [status, behavior, search, lang],
    6000,
  );

  async function ask(text: string) {
    if (!backend || text.trim().length < 2) return;
    setQ(text);
    setSearching(true);
    setSearchError(null);
    try {
      setSearch(await backend.search(text.trim()));
    } catch (e) {
      setSearchError((e as Error).message);
    } finally {
      setSearching(false);
    }
  }

  return (
    <div className="space-y-6">
      <AppHead
        eyebrow="Incident history"
        title={
          <>
            Every alert, <em>and</em> what was decided.
          </>
        }
        meta={list.data ? `${list.data.total} incident${list.data.total === 1 ? "" : "s"}${search ? " matching your question" : ""}` : "loading…"}
        actions={<LangSwitch />}
      />

      <form
        onSubmit={(e: FormEvent) => {
          e.preventDefault();
          ask(q);
        }}
        className="rounded-2xl border border-border bg-surface p-4"
      >
        <label htmlFor="ask" className="label-mono mb-1.5 block">
          Ask in plain words · english or hinglish
        </label>
        <div className="flex gap-2">
          <div className="relative flex-1">
            <SearchIcon aria-hidden className="absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted" />
            <Input id="ask" value={q} onChange={(e) => setQ(e.target.value)} placeholder="open concealment alerts on floor 1 today" className="pl-9" />
          </div>
          <Button type="submit" disabled={searching || q.trim().length < 2} className="shrink-0">
            {searching && <Spinner />}
            Ask
          </Button>
        </div>
        <div className="mt-3 flex flex-wrap gap-2">
          {EXAMPLES.map((ex) => (
            <button key={ex} type="button" onClick={() => ask(ex)} className="rounded-full border border-foreground/20 px-3 py-1 text-xs text-ink-soft hover:border-foreground">
              {ex}
            </button>
          ))}
        </div>
        {searchError && <p className="mt-3 text-sm text-danger">{searchError}</p>}
        {search && (
          <div className="mt-4 flex flex-wrap items-start justify-between gap-3 rounded-xl bg-surface-2 p-4">
            <div>
              <p className="display text-2xl">{search.text}</p>
              <p className="meta mt-1">{search.understood}</p>
            </div>
            <Button
              variant="secondary"
              onClick={() => {
                setSearch(null);
                setQ("");
              }}
            >
              Clear search
            </Button>
          </div>
        )}
      </form>

      {!search && (
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div role="radiogroup" aria-label="Status" className="flex flex-wrap gap-2">
            {STATUSES.map(([v, label]) => (
              <button key={v} type="button" role="radio" aria-checked={status === v} onClick={() => setStatus(v)}>
                <Chip tone={status === v ? "active" : "outline"} className="min-h-9 px-4 text-sm">
                  {label}
                </Chip>
              </button>
            ))}
          </div>
          <div role="radiogroup" aria-label="Behaviour" className="flex flex-wrap gap-2">
            {BEHAVIORS.map((b) => (
              <button key={b} type="button" role="radio" aria-checked={behavior === b} onClick={() => setBehavior(behavior === b ? null : b)}>
                <Chip tone={behavior === b ? "active" : "tag"} className="min-h-9 px-4 text-sm">
                  {BEHAVIOR_LABEL[b].replace("Possible ", "")}
                </Chip>
              </button>
            ))}
          </div>
        </div>
      )}

      {list.error && <ErrorNote error={list.error} onRetry={list.reload} />}
      {list.loading && <LoadingNote text="loading incidents…" />}
      {list.data?.incidents.length === 0 && <Empty title="Nothing matches.">Try another filter or question.</Empty>}

      <ul className="grid gap-3 lg:grid-cols-2 [&>*]:min-w-0">
        {list.data?.incidents.map((inc) => (
          <li key={inc.id}>
            <IncidentRow inc={inc} />
          </li>
        ))}
      </ul>
    </div>
  );
}
