# Action recognition results: YOLOv8 + ByteTrack + MediaPipe + LSTM (test split, 36 clips)

| Metric | Value |
|---|---|
| Accuracy (3-class) | 72.2% |
| Macro F1 | 0.725 |
| False alarm rate (normal flagged) | 16.7% |
| False staff alerts (non-theft called conceal) | 33.3% |
| Conceal recall | 83.3% |
| Speed | 46494.4 FPS on synthetic data |

## Per class

| Class | Precision | Recall | F1 | Clips |
|---|---|---|---|---|
| normal | 100.0% | 83.3% | 0.909 | 12 |
| pick | 75.0% | 50.0% | 0.600 | 12 |
| conceal | 55.6% | 83.3% | 0.667 | 12 |

## Confusion matrix (rows = true, columns = predicted)

| | normal | pick | conceal |
|---|---|---|---|
| **normal** | 10 | 0 | 2 |
| **pick** | 0 | 6 | 6 |
| **conceal** | 0 | 2 | 10 |

Window level (515 test windows of 2.0 s): accuracy 61.4%, macro F1 0.624.

## Time per frame (ms)

| Stage | ms |
|---|---|
| decode | 0.00 |
| detect | 0.00 |
| track | 0.00 |
| logic | 0.00 |
| pose | 0.00 |
| classify | 0.02 |

Model: `runs/action_synth/lstm.pt`, detector `synthetic`, pose `lite`. Mean temporary person IDs per clip: 1.4.
Clip thresholds (fitted on val): `{'conceal_p': 0.9, 'pick_p': 0.8}`
