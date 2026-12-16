# Retail Guard (DrishtiCart)

**Low-cost theft and unscanned-item checks for small Indian stores, using the CCTV they already have.**

[![CI](https://github.com/Adityaxsahni/retail-guard/actions/workflows/ci.yml/badge.svg)](https://github.com/Adityaxsahni/retail-guard/actions/workflows/ci.yml)
[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/Adityaxsahni/retail-guard)

An edge box watches each camera with **YOLOv8-pose + ByteTrack** and classifies 2-second body-keypoint windows
with an **ST-GCN** graph network (normal, concealing an item, damaging an item). On a detection it sends a signed
webhook at once and uploads a **10-second clip (5 s before, 5 s after) with every head blurred**. The **FastAPI**
server stores it in **PostgreSQL**, caches a flag in **Redis**, pushes the alert to the staff app, and keeps a
**virtual cart** per shopper that is compared with the bill. When that customer reaches a till, the **POS
interlock** puts the checkout **on hold pending staff review**. A supervisor watches the clip and decides:
false alarm, item surrendered, customer pays, or escalate.

**The system flags; a person decides.** No face pictures are stored (optional face recognition keeps only encrypted templates, see docs/privacy.md), customers are known only by the pass code they scan,
and no one is ever blocked automatically (India's DPDP Act 2023).

## Live

The store server, website and staff app run on Render: **https://retail-guard.onrender.com** (staff app: [/app](https://retail-guard.onrender.com/app/login/), API docs: [/docs](https://retail-guard.onrender.com/docs))
(free tier: after 15 minutes without visitors it sleeps, and the first visit takes about a minute to wake it).

The hosted store, "Anand Super Mart, Bengaluru", has five **simulated** CCTV cameras and **simulated** shoppers,
because a cloud server has no cameras attached. Everything that processes them is the real system: the edge
pipeline (pose -> ST-GCN -> ring buffer -> signed webhook -> clip upload), the API, the database rules, the till
holds, the NLP alert text and search. A fresh server starts with a week of store history written through the same
rules, and fills in the hours it was asleep. Staff logins are given out by the store admin.

On the free server (0.1 CPU) the edge node runs **event-driven**: cameras send a snapshot every second and run at
full rate (15 fps pose -> ST-GCN) only while a customer is acting in view. `LIVE_CAMERAS=full` classifies every
frame of every camera, as an in-store edge box does; that needs about one CPU core.

| | |
|---|---|
| Website | what it does, how it works, measured results with caveats, hardware and setup, privacy |
| Staff app (`/app`) | live alerts, incident review with clip, cart vs bill, English / Hindi / Hinglish alert text, audit trail, POS holds and overrides, cameras, system health, store settings, plain-language search |
| Phone | the staff app is a PWA: open it on a phone and **Add to Home Screen** |
| API docs | `/docs` (OpenAPI) |

## Architecture

![Architecture](docs/img/architecture.png)

| Layer | Where | What |
|---|---|---|
| Edge AI pipeline | `edge/` | YOLOv8-pose + ByteTrack, ST-GCN, 10 s ring buffer, head blur, HMAC-signed webhook, simulated cameras |
| Store server | `server/` | FastAPI REST + WebSocket, PostgreSQL (SQLAlchemy 2 + Alembic), Redis (flags, pub/sub, frame buffer), staff auth with roles, audit log |
| POS integration | `pos/` + `server/services.py` | interlock client for billing software, HTTP 423 hold, override with reason, cart-vs-bill check |
| Website + staff app | `web/` | Next.js 16 + Tailwind 4 static export served by the API, PWA |
| NLP | `nlp/` | alert text (en / hi / hinglish), plain-language incident search, product-name NER + fuzzy matching |
| Classical vs deep | `edge/train.py`, `cv/` | rules vs random forest vs LSTM vs ST-GCN; v1 OpenCV / YOLOv8 / MediaPipe baselines |
| Hosted store | `server/live.py`, `server/history.py`, `render.yaml` | simulated cameras + shoppers + shift lead for a cloud deployment, store history backfill, Render blueprint |
| Docs | `docs/` (MkDocs) | architecture, data flow, edge pipeline, POS, NLP, privacy, deployment, testing, limitations; API, schema, ER generated from code |

## Run it

**Docker (one container, like the hosted version):**

```bash
docker build -t retail-guard .
docker run -p 7860:7860 -e STAFF_PINS=admin:482913,supervisor:250731,cashier:771204 retail-guard
# http://localhost:7860
```

**Store stack (PostgreSQL + Redis + API + edge node):** `cp .env.example .env`, change the secrets, `docker compose up -d`.

**From source (Python 3.11+, Node 22):**

```bash
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cd web && npm ci && npm run build && cd ..
python -m server.live --port 8000                          # http://127.0.0.1:8000
```

Without `STAFF_PINS` the development logins are `admin / 1111`, `supervisor / 2222`, `cashier / 3333`.
As admin, **Health -> commissioning walk-through** stages a scripted customer on the simulated cameras.

**Real camera:** `python -m edge.worker --camera CAM-1-APPAREL --source rtsp://...` against a running server
(see [docs/edge-pipeline.md](docs/edge-pipeline.md)). It runs YOLOv8-pose (people + 17 body points), YOLOv8
(products and bags, `--object-weights yolov8n.pt` or your fine-tuned `best.pt`, every `--object-every 3` frames)
and, once `python -m edge.faces download` has fetched the OpenCV face models and the store has turned it on,
face recognition. The Cameras page draws people, products, bags and skeletons over the live picture.

## Common commands

```bash
python -m pytest tests -q                  # Python tests (TEST_DATABASE_URL=postgresql+psycopg://... for PostgreSQL)
cd web && npm test && npm run lint && npm run typecheck
python -m edge.train                       # ST-GCN + rules / RF / LSTM baselines -> results/edge_compare/table.md
python -m edge.stgcn_np export models/stgcn.pt   # NumPy weights for servers without PyTorch
python -m edge.faces download              # OpenCV YuNet + SFace face models (~39 MB) -> models/faces/
python -m server.history --days 7          # write store history into an empty database
python -m pos.interlock C-1003 --sku ELE-CABLE-C     # console till against the API
python scripts/gen_docs.py && mkdocs serve # docs site
```

CI runs the Python tests on SQLite and PostgreSQL 16, lint + types + tests + build for the web app, and builds
and smoke-tests the Docker image. Render redeploys on every push to `main`.

**Deploy your own:** press *Deploy to Render* above, sign in with GitHub, and enter `STAFF_PINS`
(`admin:...,supervisor:...,shiftlead:...,cashier:...,cashier2:...`). Render creates the web service, PostgreSQL and
Key Value (Redis) from [render.yaml](render.yaml).

## Results (and what they do not mean)

Keypoint action recognition, 900 test windows ([full table](results/edge_compare/table.md)):

| Method | Accuracy | False alarm rate | Noisy-keypoint accuracy |
|---|---|---|---|
| Classical rules (2 thresholds) | 67.1% | 16.3% | 36.4% |
| Random forest (40 motion features) | 95.8% | 7.3% | 87.4% |
| LSTM (2x96) | 94.3% | 9.0% | 90.6% |
| **ST-GCN (COCO-17 graph)** | **98.6%** | **3.7%** | **96.3%** |

**These numbers come from synthetic stick-figure keypoints**, because no public retail skeleton dataset or weights
exist. They show that the pipeline works end to end. They say nothing about real shoplifting footage. On a real
walking video the model raised false alarms (3 in about 80 s with size and joint gating). Before use in a shop,
retrain on labelled clips from that shop: `python -m edge.extract` then
`python -m edge.train --data data/processed/keypoints.npz`. The hosted store's detection thresholds (0.85
event-driven, 0.93 full) are tuned for its simulated cameras.

## Privacy

* Heads are blurred on the edge box before any frame or clip leaves it; no face picture is stored.
* Face recognition (added 16 Dec 2026, off until the store confirms its consent notice): the edge sends a 128-number
  SFace embedding per person, the server keeps it AES-GCM encrypted under a visitor code (V-00042), deletes it
  30 days after the last visit or on request, and a watchlist match only notifies staff. See docs/privacy.md for
  the DPDP consent gap that remains.
* Customers are a pass code only. Name and phone columns stay empty unless `ALLOW_CUSTOMER_PII` is set with written consent.
* An alert never blocks anyone: it holds one checkout until a person decides, and every decision, hold, override
  and settings change is in the audit log.
* Clips of closed incidents are deleted after the retention period (30 days by default).

More: [docs/privacy.md](docs/privacy.md), [docs/limitations.md](docs/limitations.md).

## Project

B.Tech CSE (AI) 7th semester project for NLP (151701) and Image Processing & Computer Vision (157705).
The v1 step-by-step work (classical baseline, YOLOv8 + ByteTrack, MediaPipe + LSTM, virtual cart, NLP, Step 9
comparison) is in `cv/`, `backend/cart/`, `nlp/` and [docs/V1_README.md](docs/V1_README.md).

MIT licensed.
