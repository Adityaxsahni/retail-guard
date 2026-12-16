# System architecture

Heavy video work runs **near the cameras** (edge), so only small events, a few JPEG previews and 10-second
clips cross the network. Transactions, holds and incident review run in the **core backend**.

<!-- diagram: architecture -->
```mermaid
flowchart LR
  subgraph EDGE["Store edge box (PC / Jetson)"]
    CAM["CCTV / RTSP / webcam<br/>or simulated camera"] --> POSE["YOLOv8-pose<br/>+ ByteTrack"]
    POSE --> BLUR["Head blur<br/>(privacy at source)"]
    BLUR --> RING["Ring buffer<br/>last 5 s"]
    POSE --> STGCN["ST-GCN<br/>2 s windows"]
    STGCN --> DEDUP["k-of-n + cooldown<br/>dedup"]
    DEDUP -->|event| SEND["Signed sender<br/>(retries)"]
    RING --> CLIP["Clip recorder<br/>5 s pre + 5 s post"]
    DEDUP --> CLIP
    CLIP -->|H.264 MP4| SEND
  end
  subgraph CORE["Core backend (FastAPI)"]
    ING["Ingestion & alert service<br/>/api/incidents, /api/edge/*"]
    POSAPI["POS interlock API<br/>/api/pos/check-flag, /checkout"]
    ADM["Admin & audit service<br/>resolve, override, config"]
    WS["WebSocket /ws/alerts"]
  end
  REDIS[("Redis<br/>flags, pub/sub,<br/>frame streams")]
  PG[("PostgreSQL<br/>customers, incidents,<br/>clips, POS locks, audit")]
  MEDIA[("Clip storage<br/>MEDIA_DIR")]
  SEND -->|HTTPS + HMAC| ING
  ING --> PG
  ING --> REDIS
  ING --> MEDIA
  POSAPI --> REDIS
  POSAPI --> PG
  ADM --> PG
  ADM --> REDIS
  REDIS -->|pub/sub| WS
  WS --> DASH["Admin dashboard<br/>Next.js + Tailwind"]
  DASH -->|REST| ADM
  TILL["POS terminal<br/>(pos/interlock.py or /pos page)"] -->|REST| POSAPI
```

## Components and responsibilities

| Component | Code | Responsibility |
|---|---|---|
| Edge worker | `edge/worker.py` | one thread per camera: read, pose + track, blur heads, ring buffer, ST-GCN, events, clips, live JPEGs, heartbeat |
| Pose front end | `edge/pose.py` | YOLOv8-pose (Ultralytics) + ByteTrack, temporary track ids; low-confidence people are blurred but not analysed |
| Action model | `edge/stgcn.py`, `edge/detector.py` | ST-GCN on the COCO-17 graph; 2-of-3 windows over threshold; 30 s cooldown per person and behaviour |
| Ring buffer | `edge/ring_buffer.py` | keeps only the last 5 s in RAM; on an event records 5 s more and encodes one 10 s H.264 MP4 |
| Edge client | `edge/client.py` | HMAC-signed HTTP, retries with back-off; backend is idempotent on `event_uid` |
| Ingestion & alert | `server/services.py: ingest_incident, attach_clip` | store incident + clip metadata, link to customer, set flag, hold a till the customer is already at, publish |
| POS interlock | `server/services.py: check_flag, checkout, require_unlocked` | Redis flag lookup (~1 ms), create hold, refuse billing with 423, cart-vs-bill check |
| Admin & audit | `server/services.py: resolve_incident, override_terminal, ...` | staff decisions, manual override / hold, settings, audit log |
| Realtime | `server/main.py: /ws/alerts` | Redis pub/sub -> every connected dashboard (works with several API workers) |
| Dashboard | `web/app/*` | Live Command, Incident History, System Health, Store Config, POS terminal |
| POS middleware | `pos/interlock.py` | what a real billing app embeds: `before_billing`, `checkout`, `guard`, fail-open / fail-closed |

## Technology choices

| Need | Choice | Why |
|---|---|---|
| Pose on cheap hardware | YOLOv8n-pose | one network for boxes + keypoints; 6-12 FPS on a laptop CPU, real time on a Jetson / GPU; ONNX / TensorRT export |
| Actions from skeletons | ST-GCN | uses the body graph (which joints connect), small (0.5 M parameters), works on keypoints only, so no faces or clothes are learnt |
| Fast flag lookup | Redis | the till must not wait: a GET is ~1 ms; PostgreSQL is the fallback and source of truth |
| Fan-out of alerts | Redis pub/sub + WebSocket | many dashboards, many API workers, no polling |
| Live view buffer | Redis Streams (`MAXLEN ~50`) | keeps the last ~5 s of JPEGs per camera, old frames drop automatically |
| Relational state | PostgreSQL 16 + SQLAlchemy 2 + Alembic | constraints, foreign keys, JSONB, migrations; SQLite for the laptop demo |
| Dashboard | Next.js 16 (static export) + Tailwind CSS 4 | multi-page app; the export is served by FastAPI, so the demo needs no Node.js at run time |
