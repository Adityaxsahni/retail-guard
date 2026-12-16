# Presentation framework (slide by slide)

A 15-18 minute talk + 5 minute live demo + questions. Diagrams referred to are in `docs/img/` (rendered from
the Mermaid sources in these docs by `scripts/render_diagrams.py`); screenshots are in `docs/img/screens/`.
Speaker notes say what to say; keep slides to the bullets.

---

### Slide 1: Title
**Retail Guard: low-cost CV security and POS interlock for small stores**
Names, roll numbers, guide, department, date. Courses: NLP (151701), Image Processing & CV (157705).
*Note:* one sentence: "Ordinary CCTV spots possible concealment or damage; the till waits for a staff decision."

### Slide 2: Problem
* Small Indian stores lose revenue to shoplifting, unscanned items and damaged stock.
* Existing systems (Amazon Just Walk Out, Veesion, Everseen) need costly sensors and act automatically.
* Automatic face matching risks false accusation and clashes with the DPDP Act 2023.
*Visual:* photo-style icon row: CCTV, kirana counter, rupee loss.

### Slide 3: Objectives
1. Detect people, body pose and suspicious actions (concealment, tearing) from video.
2. Raise a real-time alert with a 10 s evidence clip.
3. Put the customer's checkout on hold until staff review (POS interlock).
4. NLP: alert text in English/Hindi/Hinglish, plain-language search, product-name matching.
5. Compare classical methods with deep learning.
6. Privacy: no faces, pass code only, human decides, audit trail.

### Slide 4: System architecture
*Visual:* `img/architecture.png`.
* Edge (near cameras) vs core backend vs clients; what crosses the network (events, clips, small JPEGs).
*Note:* walk left to right in 60 seconds.

### Slide 5: Tech stack
Table: YOLOv8-pose + ByteTrack, ST-GCN (PyTorch), FastAPI, Redis, PostgreSQL + Alembic, Next.js + Tailwind,
WebSockets, MkDocs. One line each on *why* (from Architecture -> Technology choices).

### Slide 6: Anomaly detection data flow (the core slide)
*Visual:* `img/sequence.png` (detection -> webhook -> Redis flag -> WebSocket -> POS check-flag -> 423 -> staff
decision -> unlock).
*Note:* stress "webhook at detection time, clip 5 s later" and "Redis lookup ~1 ms at the till".

### Slide 7: Edge pipeline per frame
*Visual:* `img/edge-frame.png`.
* Head blur before anything leaves the box; 5 s ring buffer; 2-of-3 windows; 30 s cooldown.

### Slide 8: Pose + ST-GCN
*Visual:* COCO-17 skeleton with graph edges + the block diagram (6 ST-GCN blocks, 32->128 channels).
* Spatial partition (root / closer / farther), learnable edge importance, 0.5 M params, ~4 ms per window CPU.
*Note:* explain graph convolution in one sentence: "a convolution whose neighbours are the connected joints".

### Slide 9: 10-second evidence buffer
*Visual:* the timeline from Data flow (t-5 ... t ... t+5), plus a still from a blurred clip.
* No continuous recording; SHA-256 per clip; metadata in `incident_clips`.

### Slide 10: Database design
*Visual:* `img/er.png`.
* 15 tables; key ones: customers (code only), customer_sessions (track <-> pass), security_incidents,
  incident_clips (video metadata), pos_terminals, pos_locks, audit_log. CHECK constraints, Alembic migration.

### Slide 11: POS interlock
*Visual:* `img/states.png` + screenshot of the red "BILLING ON HOLD" till.
* check-flag -> hold -> 423 on billing -> released only by a person (clear / surrendered / paid / override).
* Fail-open vs fail-closed when the server is unreachable.

### Slide 12: Admin dashboard
*Visual:* 4 screenshots: Live Command, Incident History, System Health, Store Config.
* Live WebSocket feed, camera grid, clip player with event marker, override controls.

### Slide 13: NLP module
* Alert generation in 3 languages (show the same alert in English and Hindi).
* Search: "kitne damage alerts aaj" -> slots -> SQL -> answer + "I read this as ...".
* Product-name matching (NER + fuzzy) for the cart-vs-bill check.

### Slide 14: Results: classical vs deep
*Visual:* table from `reference/evaluation.md` (test and noisy test): rules 67% -> RF 96% -> LSTM 94% ->
ST-GCN 98.6%; false alarms 16% -> 3.7%; latency per window.
* Real-video check: pipeline runs at 6-12 FPS on CPU; synthetic-trained model gives false alarms.
*Note:* say clearly that the numbers are on synthetic data, and that this is why the lock is a hold.

### Slide 15: Privacy and ethics (DPDP Act 2023)
* Spec asked for auto-lock + customer identity; we built hold-pending-review + pass code only (team decision).
* Heads blurred on the edge, 10 s clips, retention, audit log, "may have" wording, fairness risks.

### Slide 16: Testing and documentation
* 70 automated tests (backend on SQLite and PostgreSQL, edge, v1 modules, frontend).
* Docs generated from code: OpenAPI spec, SQL schema, ER diagram (MkDocs site).

### Slide 17: Live demo
Run the scenarios from [Live demo](demo.md): (1) normal shopper, (2) concealment -> hold -> surrender,
(3) damage -> customer pays + unscanned dialog, (4) false alarm cleared, (5) manual override, (6) Hinglish search.
*Backup:* screenshots / recorded walkthrough if the laptop fails.

### Slide 18: Limitations and future work
Synthetic data, cross-camera identity, real product detector for the virtual cart, crowds, fairness;
Jetson/TensorRT, Hindi SMS alerts, learning thresholds from staff decisions.

### Slide 19: Conclusion
* A working end-to-end system on a laptop, no special sensors; staff stay in control.
* Next step: real labelled clips from a partner store.

### Slide 20: Questions (+ backup slides)
Backup: API summary table, settings table, ST-GCN training curve, per-class confusion matrix, cost estimate
(edge PC / Jetson + existing CCTV).
