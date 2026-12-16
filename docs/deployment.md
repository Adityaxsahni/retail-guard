# Setup and deployment

## Hosted (Hugging Face Spaces, free)

`.github/workflows/deploy.yml` pushes the server, models and staff app to a Docker Space named `retail-guard`
on every push to `main` (`deploy/huggingface/push.py`). Repository secrets:

| Secret | What |
|---|---|
| `HF_TOKEN` | Hugging Face token with **write** access (Settings -> Access Tokens) |
| `STAFF_PINS` | `admin:...,supervisor:...,cashier:...,cashier2:...,shiftlead:...`, copied to the Space as a secret |

The Space runs `python -m server.live`: SQLite in `/tmp` and in-process Redis (the free tier has no persistent
disk, so a restart starts a fresh store with a new week of history), five simulated cameras and simulated
shoppers. Free Spaces sleep after 48 hours without visitors; the first visit wakes them (about a minute).
To keep data across restarts set a `DATABASE_URL` Space secret to a managed PostgreSQL (e.g. Neon free tier).

## Laptop (no Docker, no cameras)

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cd web && npm ci && npm run build && cd ..
python -m server.live --port 8000                         # http://127.0.0.1:8000
```

SQLite file + in-process Redis stand-in (fakeredis). `python -m server.serve` runs the API and staff app only.

## Full stack with Docker Compose

```bash
cp .env.example .env          # change EDGE_SECRET, TOKEN_SECRET, POSTGRES_PASSWORD
docker compose up -d db redis
alembic upgrade head          # or let the API do it on start
docker compose up -d api edge-sim
```

| Service | Image | Port |
|---|---|---|
| `db` | postgres:16 | 127.0.0.1:5432 |
| `redis` | redis:7-alpine | 127.0.0.1:6379 |
| `api` | built from `Dockerfile` (`python -m server.serve --host 0.0.0.0`) | 8000 |
| `edge-sim` | same image, `python -m edge.worker --sim` | - |

## Environment variables

| Variable | Default | Notes |
|---|---|---|
| `DATABASE_URL` | SQLite in `data/processed/` | `postgresql+psycopg://user:pass@host:5432/db` |
| `REDIS_URL` | `redis://127.0.0.1:6379/0` | falls back to in-process fakeredis with a warning if unreachable |
| `EDGE_SECRET` | dev value | shared by server and edge workers (HMAC) |
| `TOKEN_SECRET` | dev value | signs staff tokens |
| `MEDIA_DIR` | `data/media` | evidence clips |
| `SEED_DEMO` | `true` | creates the store, cameras, terminals and staff on first start |
| `STAFF_PINS` | dev PINs | `user:pin,...` for admin, supervisor, shiftlead, cashier, cashier2 |
| `STORE_CODE` / `STORE_NAME` / `STORE_CITY` | BLR-01 / Anand Super Mart / Bengaluru | store profile |
| `HISTORY_DAYS` | 7 | `server.live`: days of store history written into an empty database |
| `LIVE_CAMERAS` / `LIVE_STORE` | 1 / 1 | `server.live`: simulated cameras / simulated shoppers and shift lead |
| `SHIFT_REVIEW_MIN` | 20 | `server.live`: the shift lead reviews alerts nobody decided on after this long |
| `ALLOW_CUSTOMER_PII` | `false` | see Privacy |
| `CORS_ORIGINS` | localhost:3000 | for `npm run dev` |

## Dashboard development

```bash
cd web && npm install
NEXT_PUBLIC_API_BASE=http://127.0.0.1:8000 npm run dev     # http://localhost:3000
npm run build                                               # static export -> web/out (served by the API)
npm test                                                    # unit tests of lib/format.js
```

## Real cameras

Add each camera on **Store Config** (code, floor, section, stream URL), then on the edge box:

```bash
API_URL=http://store-server:8000 EDGE_SECRET=... python -m edge.worker --camera CAM-1-APPAREL \
    --source rtsp://user:pass@192.168.1.20:554/stream1
```

## Before anything but a classroom demo

* change all demo PINs (`users` table) and both secrets; put the API behind HTTPS (Caddy / nginx);
* keep the API on the shop LAN; open it to the internet only through a VPN;
* retrain ST-GCN on real, consented, labelled clips and re-check false alarm rates;
* put up consent signage; set clip retention.
