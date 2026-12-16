# Retail Guard (DrishtiCart v2)

**Smart retail security and POS integration for small Indian stores**: ordinary CCTV, an edge AI box,
a FastAPI backend and a Next.js dashboard. B.Tech CSE (AI) 7th semester project for the NLP and
Image Processing & Computer Vision courses.

!!! abstract "In one paragraph"
    An edge worker watches each camera with **YOLOv8-pose** (person boxes + 17 body keypoints, tracked with
    ByteTrack) and classifies 2-second keypoint windows with an **ST-GCN** graph network into normal,
    *concealing merchandise* or *tearing / damaging merchandise*. On a detection it posts a signed **webhook** at
    once and uploads a **10-second clip (5 s before, 5 s after)** with every head blurred. The **FastAPI**
    backend stores the incident in **PostgreSQL**, caches a security flag in **Redis** and pushes the alert over
    **WebSockets** to the dashboard. When the customer scans their pass at the till, the **POS interlock**
    (`/api/pos/check-flag`) puts that terminal **on hold pending staff review**; billing is refused (HTTP 423)
    until a supervisor watches the clip and clears it, the item is surrendered or paid for, or a supervisor
    overrides the hold. The system flags; a person decides.

## What is in the box

| Layer | Where | What |
|---|---|---|
| Edge AI pipeline | `edge/` | YOLOv8-pose + ByteTrack, ST-GCN, 10 s ring buffer, head blur, webhook, simulated cameras |
| Backend | `server/` | FastAPI REST + WebSocket, Redis (flags, pub/sub, frame buffer), PostgreSQL (SQLAlchemy + Alembic) |
| POS integration | `pos/` + `server/services.py` | interlock middleware client, 423 billing lock, override, cart-vs-bill check |
| Dashboard | `web/` | Next.js 16 + Tailwind 4: Live Command, Incident History, System Health, Store Config, POS terminal |
| NLP | `nlp/` | alert text in English / Hindi / Hinglish, plain-language incident search, product-name matching |
| Classical vs deep | `edge/train.py`, `cv/` | rules vs random forest vs LSTM vs ST-GCN; v1 Step 3-9 video baselines kept |
| Docs | `docs/`, `scripts/gen_docs.py` | this site; API, schema and ER diagram generated from the code |

## Quick start (no cameras, no Docker)

```bash
pip install -r requirements.txt        # PyTorch first, see README
cd web && npm ci && npm run build && cd ..
python -m server.live --port 8000      # API + staff app + 5 simulated cameras on http://127.0.0.1:8000
```

Sign in as `supervisor / 2222` (development PINs; set `STAFF_PINS` for anything others can reach). As `admin / 1111`
open Health -> commissioning walk-through to stage a concealment. See [Presentation runbook](demo.md).

## What changed from v1 (Steps 1-9)

| v1 (DrishtiCart Steps 1-9) | v2 (this system) |
|---|---|
| Offline video runs, Step 6 checks after billing | Live edge workers, alert in < 1 s, clip 5 s later |
| MediaPipe + LSTM (pick / conceal / normal) | YOLOv8-pose + ST-GCN (normal / conceal / damage); LSTM kept as baseline |
| React + Vite dashboard, SSE | Next.js + Tailwind multi-page admin, WebSockets via Redis pub/sub |
| SQLite / PostgreSQL tables for carts and checks | Full PostgreSQL schema with Alembic migrations, Redis cache |
| Alert only, never blocks | POS **hold pending staff review** (decision taken with the project owner, see [Privacy](privacy.md)) |
| Temporary customer number per video | Pass code scanned at entry and at the till (no name, phone or face) |

Reused from v1: the head-blur idea, the virtual cart, the NLP alert writer / time parser / fuzzy product
matcher, the classical baselines and the Step 9 comparison, the test-first style.
