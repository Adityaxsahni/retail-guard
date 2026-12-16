# Anomaly detection data flow

## End to end: detection -> alert -> POS hold -> staff decision

<!-- diagram: sequence -->
```mermaid
sequenceDiagram
  autonumber
  participant C as Camera
  participant E as Edge worker
  participant A as FastAPI
  participant R as Redis
  participant P as PostgreSQL
  participant D as Dashboard
  participant T as POS till
  participant S as Supervisor
  Note over C,A: Entry: pass C-1003 scanned, track 107 bound to it (POST /api/edge/checkin)
  C->>E: frames (15 fps)
  E->>E: YOLOv8-pose + ByteTrack, blur heads, push to 5 s ring buffer
  E->>E: ST-GCN every 0.4 s per person, CONCEALMENT p>=0.70 in 2 of 3 windows
  E->>A: POST /api/incidents (HMAC, event_uid, track 107, p=0.97)
  A->>P: INSERT security_incidents (OPEN), incident_clips (PENDING)
  A->>R: SET rg:flag:C-1003
  A->>R: PUBLISH rg:alerts incident.created
  R-->>D: WebSocket alert (under 1 s after detection)
  E->>E: keep recording 5 s, encode 10 s H.264
  E->>A: PUT /api/edge/incidents/{uid}/clip (+ X-Edge-Meta)
  A->>P: UPDATE incident_clips READY (sha256, fps, size)
  R-->>D: incident.clip_ready (player loads)
  T->>A: POST /api/pos/check-flag {POS-2, C-1003}
  A->>R: GET rg:flag:C-1003 (~1 ms)
  A->>P: INSERT pos_locks (is_locked), terminal LOCKED
  A-->>T: FLAGGED, on hold pending staff review
  T->>A: POST /api/pos/checkout
  A-->>T: 423 Locked
  S->>D: watches the clip
  D->>A: POST /api/incidents/1/resolve {surrendered}
  A->>P: incident RESOLVED, cart item RETURNED, lock released, audit_log
  A->>R: DEL rg:flag:C-1003, PUBLISH pos.unlocked
  R-->>T: unlocked (WebSocket) -> billing continues
```

## Per frame on the edge

<!-- diagram: edge-frame -->
```mermaid
flowchart TD
  F["frame t"] --> P["YOLOv8-pose + ByteTrack<br/>boxes, 17 keypoints, track ids"]
  P --> B["blur every head<br/>(even low-confidence people)"]
  B --> RB["ring buffer: drop frames older than 5 s"]
  B --> LIVE["every 0.12 s: JPEG -> Redis stream (live grid)"]
  P --> G{"person tall enough (>=110 px)<br/>and arm / hip joints visible?"}
  G -- no --> X["not classified"]
  G -- yes --> H["append keypoints to the track's history"]
  H --> W{"0.4 s since last<br/>window for this track?"}
  W -- yes --> RS["resample last 2 s to 30 frames @ 15 fps,<br/>centre on hips, scale by torso"]
  RS --> M["ST-GCN -> p(normal, conceal, damage)"]
  M --> K{"p >= threshold in<br/>2 of the last 3 windows?"}
  K -- yes --> CD{"no alert for this track +<br/>behaviour in last 30 s?"}
  CD -- yes --> EV["event: webhook now,<br/>start clip recorder"]
```

## The 10-second evidence clip

```
time   t-5 s ........................ t (detection) ........................ t+5 s
ring   [ frames already in RAM, heads blurred ]
rec                                  [ recorder keeps collecting 5 s more ]
clip   [============================ one 10 s H.264 MP4, faststart ============================]
       webhook sent here ----------------^ (POS hold can start before the clip exists)
```

* Nothing is recorded continuously: frames older than 5 s are dropped from RAM.
* The webhook goes out **at detection time**, not after 5 s, so a customer walking straight to the till
  is already flagged. The clip follows; the dashboard shows "clip uploading..." until it arrives.
* Several overlapping events each get their own recorder.
* Clip metadata stored in `incident_clips`: codec, size, fps, frame count, duration, pre/post seconds,
  start/end time, SHA-256 (tamper evidence), `faces_blurred`, `retain_until`.

## Dedup and confidence rules

| Rule | Default | Why |
|---|---|---|
| Window | 30 frames = 2 s at 15 fps (resampled from any camera fps) | long enough for reach -> hide; same as training |
| Stride | 0.4 s per person | ~5 windows per action |
| k of n | 2 of the last 3 windows over threshold | one odd window does not alert |
| Thresholds | conceal 0.70, damage 0.75 (Store Config) | trade misses for false holds |
| Cooldown | 30 s per (track, behaviour) | one incident per act, not one per window |
| Idempotency | `event_uid` unique in `security_incidents` | edge retries never duplicate |

## Customer identity, without faces

1. The customer scans their store pass / QR at the entry kiosk. The entry camera's track id at that moment is
   bound to the pass code (`customer_sessions`).
2. An incident carries the **track id**; the backend finds the active session -> customer code.
3. If the track cannot be linked (no pass, track lost), the incident is "not linked": a supervisor can link it
   from the dashboard, or the cashier sees nothing and the staff decide in person.
4. At the till the pass is scanned again -> `check-flag`.

In the simulator each customer keeps one track id across cameras. A real multi-camera store needs
cross-camera re-identification (by clothing colour / gait, never faces) or one camera per zone with hand-over:
see [Limitations](limitations.md).
