# Action recognition results: YOLOv8 + ByteTrack + MediaPipe + LSTM (keypoints only) (test split, 36 clips)

| Metric | Value |
|---|---|
| Accuracy (3-class) | 80.6% |
| Macro F1 | 0.802 |
| False alarm rate (normal flagged) | 41.7% |
| False staff alerts (non-theft called conceal) | 4.2% |
| Conceal recall | 83.3% |
| Speed | 40479.6 FPS on synthetic data |

## Per class

| Class | Precision | Recall | F1 | Clips |
|---|---|---|---|---|
| normal | 100.0% | 58.3% | 0.737 | 12 |
| pick | 66.7% | 100.0% | 0.800 | 12 |
| conceal | 90.9% | 83.3% | 0.870 | 12 |

## Confusion matrix (rows = true, columns = predicted)

| | normal | pick | conceal |
|---|---|---|---|
| **normal** | 7 | 4 | 1 |
| **pick** | 0 | 12 | 0 |
| **conceal** | 0 | 2 | 10 |

Window level (515 test windows of 2.0 s): accuracy 71.7%, macro F1 0.728.

## Time per frame (ms)

| Stage | ms |
|---|---|
| decode | 0.00 |
| detect | 0.00 |
| track | 0.00 |
| logic | 0.00 |
| pose | 0.00 |
| classify | 0.02 |

Model: `runs/action_synth/lstm_nocontext.pt`, detector `synthetic`, pose `lite`. Mean temporary person IDs per clip: 1.4.
Clip thresholds (fitted on val): `{'conceal_p': 0.95, 'pick_p': 0.6}`
