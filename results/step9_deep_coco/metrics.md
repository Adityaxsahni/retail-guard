# Deep pipeline results: YOLOv8 + ByteTrack + rules (test split, 9 clips)

| Metric | Value |
|---|---|
| Accuracy (3-class) | 33.3% |
| Macro F1 | 0.167 |
| False alarm rate (normal flagged) | 0.0% |
| False staff alerts (non-theft called conceal) | 0.0% |
| Conceal recall | 0.0% |
| Speed | 29.5 FPS on CPU (x86_64) |

## Per class

| Class | Precision | Recall | F1 | Clips |
|---|---|---|---|---|
| normal | 33.3% | 100.0% | 0.500 | 3 |
| pick | 0.0% | 0.0% | 0.000 | 3 |
| conceal | 0.0% | 0.0% | 0.000 | 3 |

## Confusion matrix (rows = true, columns = predicted)

| | normal | pick | conceal |
|---|---|---|---|
| **normal** | 3 | 0 | 0 |
| **pick** | 3 | 0 | 0 |
| **conceal** | 3 | 0 | 0 |

## Time per frame (ms)

| Stage | ms |
|---|---|
| decode | 0.59 |
| detect | 33.09 |
| track | 0.34 |
| logic | 0.01 |

Weights: `yolov8n.pt` (Ultralytics 8.4.239). Mean temporary person IDs per clip: 1.0.
Rules used (fitted on train): `{'min_person_frac': 0.2, 'pick_held_s': 0.5, 'conceal_held_s': 0.3}`
