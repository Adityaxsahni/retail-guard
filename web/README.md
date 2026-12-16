# Retail Guard (DrishtiCart): website and staff app

One responsive Next.js project with two parts, styled after NoteMind's design system
(paper-and-ink, Instrument Serif headlines with an italic word, JetBrains Mono labels,
pill buttons, hatched tiles instead of photos, rounded-2xl hairline cards).

| Part | Routes | What it is |
|---|---|---|
| Public website | `/`, `/features`, `/how-it-works`, `/results`, `/setup`, `/privacy`, `/about` (FAQ, contact), 404 | What the system does, the pipeline and incident life cycle, measured results with caveats, hardware and install, privacy/DPDP |
| Staff app | `/app/login`, `/app/live`, `/app/incidents`, `/app/incident?id=`, `/app/pos`, `/app/cameras`, `/app/health`, `/app/settings` | Live alerts, incident review (clip, alert text in English/Hindi/Hinglish, cart vs bill, audit trail, clear/surrendered/paid/escalate), POS holds and overrides, pass check, cameras, system health, detection settings |

Phones get a top bar and a bottom tab bar; laptops get a sidebar. The staff app is a PWA:
open it on a phone and choose **Add to Home Screen** for a full-screen app with its own icon.

## How the staff app talks to the store

The app signs in to the Retail Guard store server with a username + PIN (`POST /api/auth/login`) and then uses
its endpoints with the bearer token (`/api/incidents`, `/api/pos/*`, `/api/cameras`, `/api/system/health`,
`/api/search`, `/api/config`). The server serves this build itself, so app and API share one origin. To point
the app at another server, use "other store server" on the sign-in page or set `NEXT_PUBLIC_API_BASE` at build
time (that server must allow the site's origin in `CORS_ORIGINS`).

## Run

```bash
npm install
npm run dev          # http://localhost:3000
npm test             # unit tests (formatting + API client)
npm run lint && npm run typecheck
npm run build        # static export in out/
```

`out/` is plain HTML/CSS/JS; the API serves it at `/` (`FRONTEND_DIR`, default `web/out`).

## Layout

```
src/app/(site)/      public pages, shared Header + Footer
src/app/app/         staff app pages (AppShell: sidebar / bottom tabs, sign-in guard)
src/components/      ui.tsx (NoteMind-style kit), staff.tsx (incident row, terminal card,
                     camera tile, clip player, confirm dialog), icons.tsx
src/lib/             api.ts (HTTP client), session.tsx
                     (sign-in, polling, toasts), format.ts, types.ts
```

Next.js is pinned to 16.5.2: the build flagged 16.4.2 (NoteMind's pin) as having a known
security advisory.
