"use client";

import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { type FormEvent, useEffect, useState } from "react";

import { Logo, PersonIcon } from "@/components/icons";
import { Alert, Button, Eyebrow, HatchTile, Input, Label, Spinner } from "@/components/ui";
import { useSession } from "@/lib/session";
import { DEFAULT_API_BASE } from "@/lib/site";

export function LoginView() {
  const router = useRouter();
  const params = useSearchParams();
  const { ready, user, signIn } = useSession();
  const [base, setBase] = useState(params.get("server") || DEFAULT_API_BASE);
  const [showServer, setShowServer] = useState(!!params.get("server"));
  const [username, setUsername] = useState("");
  const [pin, setPin] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (ready && user) router.replace("/app/live/");
  }, [ready, user, router]);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await signIn(base.trim(), username.trim().toLowerCase(), pin);
      router.replace("/app/live/");
    } catch (err) {
      setError((err as Error).message);
      setPin("");
      setBusy(false);
    }
  }

  return (
    <div className="mx-auto grid min-h-dvh max-w-6xl items-center gap-10 px-4 py-10 sm:px-6 lg:grid-cols-[1fr_1fr]">
      <div className="hidden lg:block">
        <Link href="/" className="flex items-center gap-2">
          <Logo />
          <span className="display text-2xl">Retail Guard</span>
        </Link>
        <h1 className="display mt-10 text-7xl">
          The store, <em>in your pocket</em>.
        </h1>
        <p className="mt-5 max-w-md leading-relaxed text-ink-soft">
          Live alerts with a 10-second clip, the shopper&apos;s cart against the bill, and every till&apos;s hold in one place. The system
          flags; you decide.
        </p>
        <HatchTile caption="add to home screen for a full-screen app" className="mt-10 h-40 max-w-md rounded-3xl" />
      </div>

      <div className="mx-auto w-full max-w-md">
        <Link href="/" className="mb-8 flex items-center gap-2 lg:hidden">
          <Logo />
          <span className="display text-2xl">Retail Guard</span>
        </Link>
        <Eyebrow>Staff app · sign in</Eyebrow>
        <h2 className="display mt-2 text-5xl">
          Who&apos;s on <em>shift</em>?
        </h2>
        <p className="mt-3 text-sm text-ink-soft">Use the username and PIN your store admin gave you. Your role decides what you can do.</p>

        {error && (
          <div className="mt-4">
            <Alert>{error}</Alert>
          </div>
        )}

        <form onSubmit={submit} className="mt-6 space-y-4 rounded-2xl border border-border bg-surface p-5">
          <div>
            <Label htmlFor="user">Username</Label>
            <Input id="user" value={username} onChange={(e) => setUsername(e.target.value)} autoComplete="username" autoCapitalize="none" autoFocus />
          </div>
          <div>
            <Label htmlFor="pin">PIN</Label>
            <Input id="pin" value={pin} onChange={(e) => setPin(e.target.value)} type="password" inputMode="numeric" autoComplete="current-password" />
          </div>
          {showServer && (
            <div>
              <Label htmlFor="base">Store server address</Label>
              <Input id="base" value={base} onChange={(e) => setBase(e.target.value)} placeholder="https://store.example.com" inputMode="url" autoCapitalize="none" />
              <p className="meta mt-1">leave empty to use this site&apos;s own server</p>
            </div>
          )}
          <Button type="submit" disabled={busy || !username || !pin} className="w-full">
            {busy ? <Spinner /> : <PersonIcon className="size-4" />}
            Sign in
          </Button>
          <div className="flex items-center justify-between gap-3">
            <p className="meta">forgot your PIN? ask your store admin</p>
            {!showServer && (
              <button type="button" onClick={() => setShowServer(true)} className="meta underline-offset-2 hover:text-foreground hover:underline">
                other store server
              </button>
            )}
          </div>
        </form>
      </div>
    </div>
  );
}
