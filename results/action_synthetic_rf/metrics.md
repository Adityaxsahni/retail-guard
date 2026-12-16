# Action recognition results: YOLOv8 + ByteTrack + MediaPipe + random forest (test split, 36 clips)

| Metric | Value |
|---|---|
| Accuracy (3-class) | 72.2% |
| Macro F1 | 0.717 |
| False alarm rate (normal flagged) | 8.3% |
| False staff alerts (non-theft called conceal) | 33.3% |
| Conceal recall | 83.3% |
| Speed | 1057.1 FPS on synthetic data |

## Per class

| Class | Precision | Recall | F1 | Clips |
|---|---|---|---|---|
| normal | 100.0% | 91.7% | 0.957 | 12 |
| pick | 71.4% | 41.7% | 0.526 | 12 |
| conceal | 55.6% | 83.3% | 0.667 | 12 |

## Confusion matrix (rows = true, columns = predicted)

| | normal | pick | conceal |
|---|---|---|---|
| **normal** | 11 | 0 | 1 |
| **pick** | 0 | 5 | 7 |
| **conceal** | 0 | 2 | 10 |

Window level (515 test windows of 2.0 s): accuracy 58.1%, macro F1 0.601.

## Time per frame (ms)

| Stage | ms |
|---|---|
| decode | 0.00 |
| detect | 0.00 |
| track | 0.00 |
| logic | 0.00 |
| pose | 0.00 |
| classify | 0.95 |

Model: `runs/action_synth/rf.pkl`, detector `synthetic`, pose `lite`. Mean temporary person IDs per clip: 1.4.
Clip thresholds (fitted on val): `{'conceal_p': 0.5, 'pick_p': 0.5}`
