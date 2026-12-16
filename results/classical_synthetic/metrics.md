# Classical baseline results (test split, 6 clips)

| Metric | Value |
|---|---|
| Accuracy (3-class) | 66.7% |
| Macro F1 | 0.667 |
| False alarm rate (normal flagged) | 0.0% |
| False staff alerts (non-theft called conceal) | 25.0% |
| Conceal recall | 50.0% |
| Speed | 107.3 FPS on x86_64 |

## Per class

| Class | Precision | Recall | F1 | Clips |
|---|---|---|---|---|
| normal | 100.0% | 100.0% | 1.000 | 2 |
| pick | 50.0% | 50.0% | 0.500 | 2 |
| conceal | 50.0% | 50.0% | 0.500 | 2 |

## Confusion matrix (rows = true, columns = predicted)

| | normal | pick | conceal |
|---|---|---|---|
| **normal** | 2 | 0 | 0 |
| **pick** | 0 | 1 | 1 |
| **conceal** | 0 | 1 | 1 |

## Time per frame (ms)

| Stage | ms |
|---|---|
| preprocess | 0.19 |
| bgsub | 1.88 |
| edges | 0.23 |
| hog | 6.35 |
| zones | 0.06 |

Rules used (fitted on train): `{'reach_thresh': 0.0488, 'conceal_thresh': 0.06, 'min_person_frac': 0.05}`
