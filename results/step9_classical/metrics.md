# Classical baseline results (test split, 9 clips)

| Metric | Value |
|---|---|
| Accuracy (3-class) | 55.6% |
| Macro F1 | 0.500 |
| False alarm rate (normal flagged) | 0.0% |
| False staff alerts (non-theft called conceal) | 16.7% |
| Conceal recall | 0.0% |
| Speed | 102.0 FPS on x86_64 |

## Per class

| Class | Precision | Recall | F1 | Clips |
|---|---|---|---|---|
| normal | 100.0% | 100.0% | 1.000 | 3 |
| pick | 40.0% | 66.7% | 0.500 | 3 |
| conceal | 0.0% | 0.0% | 0.000 | 3 |

## Confusion matrix (rows = true, columns = predicted)

| | normal | pick | conceal |
|---|---|---|---|
| **normal** | 3 | 0 | 0 |
| **pick** | 0 | 2 | 1 |
| **conceal** | 0 | 3 | 0 |

## Time per frame (ms)

| Stage | ms |
|---|---|
| preprocess | 0.17 |
| bgsub | 1.47 |
| edges | 0.23 |
| hog | 7.46 |
| zones | 0.04 |

Rules used (fitted on train): `{'reach_thresh': 0.1616, 'conceal_thresh': 0.06, 'min_person_frac': 0.05}`
