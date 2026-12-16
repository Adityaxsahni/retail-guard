"use client";

import { createContext, type ReactNode, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";

import { type Backend, HttpBackend } from "./api";
import type { AlertLang, Role, User } from "./types";

/**
 * Who is signed in, to which store, and the backend that talks to it.
 * Kept in localStorage so a reload or an installed home-screen app stays signed in
 * until the token expires (the server answers 401 and the app signs out).
 */
interface Stored {
  base: string;
  token: string;
  user: User;
  lang: AlertLang;
  store?: StoreInfo;
}

export interface StoreInfo {
  code: string;
  name: string;
  city: string | null;
}

const KEY = "rg_session";

function load(): Stored | null {
  if (typeof window === "undefined") return null;
  try {
    const s = JSON.parse(localStorage.getItem(KEY) || "null");
    return s && s.token && s.user ? s : null;
  } catch {
    return null;
  }
}

interface Toast {
  id: number;
  text: string;
  tone: "success" | "error" | "info";
}

interface SessionValue {
  ready: boolean;
  user: User | null;
  base: string;
  store: StoreInfo | null;
  backend: Backend | null;
  lang: AlertLang;
  setLang: (l: AlertLang) => void;
  signIn: (base: string, username: string, pin: string) => Promise<void>;
  signOut: () => void;
  can: (role: Role) => boolean;
  toast: (text: string, tone?: Toast["tone"]) => void;
  /** Bumped after any change so open screens refetch at once. */
  version: number;
  bump: () => void;
}

const Ctx = createContext<SessionValue | null>(null);

export function SessionProvider({ children }: { children: ReactNode }) {
  const [stored, setStored] = useState<Stored | null>(null);
  const [ready, setReady] = useState(false);
  const [backend, setBackend] = useState<Backend | null>(null);
  const [toasts, setToasts] = useState<Toast[]>([]);
  const [version, setVersion] = useState(0);
  const toastId = useRef(0);

  const save = useCallback((s: Stored | null) => {
    setStored(s);
    if (s) localStorage.setItem(KEY, JSON.stringify(s));
    else localStorage.removeItem(KEY);
  }, []);

  const signOut = useCallback(() => {
    save(null);
    setBackend(null);
  }, [save]);

  // Restore on load.
  useEffect(() => {
    // after the first paint: localStorage only exists in the browser
    void Promise.resolve().then(() => {
      const s = load();
      if (s) {
        setBackend(new HttpBackend(s.base, s.token, () => signOut()));
        setStored(s);
      }
      setReady(true);
    });
  }, [signOut]);

  const signIn = useCallback(
    async (base: string, username: string, pin: string) => {
      const b = new HttpBackend(base, "", () => signOut());
      const { token, user } = await b.login(username, pin);
      b.token = token;
      let store: StoreInfo | undefined;
      try {
        const cfg = await b.config();
        store = { code: cfg.store.code, name: cfg.store.name, city: cfg.store.city };
      } catch {
        store = undefined;
      }
      setBackend(b);
      save({ base: b.base, token, user, lang: stored?.lang ?? "en", store });
    },
    [save, signOut, stored?.lang],
  );

  const toast = useCallback((text: string, tone: Toast["tone"] = "success") => {
    const id = ++toastId.current;
    setToasts((t) => [...t, { id, text, tone }]);
    setTimeout(() => setToasts((t) => t.filter((x) => x.id !== id)), 3600);
  }, []);

  const value = useMemo<SessionValue>(
    () => ({
      ready,
      user: stored?.user ?? null,
      base: stored?.base ?? "",
      store: stored?.store ?? null,
      backend,
      lang: stored?.lang ?? "en",
      setLang: (lang) => stored && save({ ...stored, lang }),
      signIn,
      signOut,
      can: (role) => {
        const rank: Record<Role, number> = { CASHIER: 1, SUPERVISOR: 2, ADMIN: 3 };
        return !!stored && rank[stored.user.role] >= rank[role];
      },
      toast,
      version,
      bump: () => setVersion((v) => v + 1),
    }),
    [ready, stored, backend, signIn, signOut, toast, version, save],
  );

  return (
    <Ctx.Provider value={value}>
      {children}
      <div aria-live="polite" className="pointer-events-none fixed inset-x-0 bottom-24 z-50 flex flex-col items-center gap-2 px-4 lg:bottom-6">
        {toasts.map((t) => (
          <div
            key={t.id}
            role="status"
            className={`animate-rise pointer-events-auto rounded-full px-5 py-2.5 text-sm font-medium shadow-card-lg ${
              t.tone === "error" ? "bg-danger text-white" : t.tone === "info" ? "bg-surface text-foreground ring-1 ring-border" : "bg-foreground text-background"
            }`}
          >
            {t.text}
          </div>
        ))}
      </div>
    </Ctx.Provider>
  );
}

export function useSession() {
  const v = useContext(Ctx);
  if (!v) throw new Error("useSession outside SessionProvider");
  return v;
}

/**
 * Load data from the backend, refresh every `every` ms while the tab is visible, and again
 * whenever something changed (version bump). Keeps the last good data on a failed refresh.
 */
export function usePoll<T>(load: (b: Backend) => Promise<T>, deps: unknown[] = [], every = 5000) {
  const { backend, version } = useSession();
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tick, setTick] = useState(0);
  const loadRef = useRef(load);
  useEffect(() => {
    loadRef.current = load;
  });

  useEffect(() => {
    if (!backend) return;
    let alive = true;
    const run = () =>
      loadRef
        .current(backend)
        .then((d) => {
          if (alive) {
            setData(d);
            setError(null);
          }
        })
        .catch((e: Error) => alive && setError(e.message));
    run();
    const t = every > 0 ? setInterval(() => document.visibilityState === "visible" && run(), every) : undefined;
    return () => {
      alive = false;
      if (t) clearInterval(t);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [backend, version, tick, every, ...deps]);

  return { data, error, loading: data === null && error === null, reload: () => setTick((x) => x + 1) };
}
