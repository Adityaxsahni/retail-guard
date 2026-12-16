## C. Real-video sanity check (no labels)

`python -m edge.worker --camera CAM-REAL-01 --source vtest.avi` (OpenCV sample: ~80 s of people walking
across a campus path, nobody concealing or tearing anything), YOLOv8n-pose + ByteTrack at 960 px,
ST-GCN trained only on synthetic data, 4-core Xeon CPU, no GPU.

| Setting | Edge FPS (pose + ST-GCN) | ST-GCN per window | Alerts raised (all false) |
|---|---|---|---|
| 640 px input, every tracked person classified | ~12 | ~10 ms | 2 (and far-away heads were missed by the blur) |
| 960 px input, every tracked person classified | ~6.6 | ~8 ms | 19 |
| 960 px input, only people >= 110 px tall with arm/hip joints >= 0.45 confidence (default) | ~6.6 | ~8 ms | 3 |

What this shows: the whole chain (pose, tracking, head blur, ring buffer, webhook, clip upload) runs on
real footage, but a model trained on stick figures raises false alarms on ordinary walking. That is
exactly why a detection only puts a **hold pending staff review** on the till, never an automatic
accusation, and why the model must be retrained on real labelled clips (`python -m edge.extract`,
then `python -m edge.train --data data/processed/keypoints.npz`) before any real use.
