# Real shoplifting footage (PoseLift): classical vs deep vs pretrained STG-NF

Data: **PoseLift** (WACV 2025): real ceiling CCTV of a US store, released as pose only (no video, no faces). 151 videos (41 with shoplifting), 107.2 min at 15 fps. 5-fold cross-validation by video: every number is on videos the model did not train on.

## Window level (2 s windows, one person each)

Accuracy, recall and false alarm rate use each classifier's own decision (argmax). STG-NF only gives an anomaly score, so it has AUC only.

| Method | Accuracy | Balanced acc. | Conceal recall | False alarm rate | Window AUC | Frame AUC |
|---|---|---|---|---|---|---|
| Classical rules (hand-written) | 87.8% | 48.5% | 8.5% | 11.5% | 0.485 | 0.491 |
| Random forest (40 hand-crafted features) | 98.9% | 51.2% | 2.7% | 0.3% | 0.683 | 0.724 |
| LSTM (from scratch) | 84.6% | 63.7% | 38.4% | 15.1% | 0.647 | 0.720 |
| ST-GCN (from scratch) | 91.1% | 64.3% | 37.0% | 8.5% | 0.721 | 0.742 |
| ST-GCN (fine-tuned from our synthetic model) | 94.1% | 69.6% | 44.6% | 5.5% | 0.708 | 0.711 |
| ST-GCN synthetic only (current model, no real data) | 34.7% | 43.2% | 15.2% | 65.4% | 0.409 | 0.619 |
| STG-NF pretrained (ShanghaiTech), no PoseLift training | - | - | - | - | 0.762 | 0.785 |
| STG-NF fine-tuned, normal only (paper protocol) | - | - | - | - | 0.744 | 0.763 |
| STG-NF fine-tuned, supervised | - | - | - | - | 0.691 | 0.768 |
| Ensemble: ST-GCN fine-tuned + STG-NF pretrained | - | - | - | - | 0.782 | 0.759 |

Published on PoseLift (unsupervised, frame AUC on the Test split): STG-NF 0.675, TSGAD 0.634, GEPC 0.606. Our frame AUC is also on the 47 Test videos.

## What staff would see, at the same alert budget

Live rule replayed per person: a window every 0.4 s, alert when 2 of the last 3 are over the threshold, 30 s cooldown. For each method, the threshold is the lowest that keeps false alerts at or under the budget over all normal footage (1.76 h); then: how many of the 41 shoplifting videos raised an alert during the act.

| Method | <= 2 false alerts/h | <= 5 false alerts/h | <= 10 false alerts/h | <= 20 false alerts/h | <= 50 false alerts/h |
|---|---|---|---|---|---|
| Classical rules (hand-written) | 0/41 | 0/41 | 0/41 | 0/41 | 0/41 |
| Random forest (40 hand-crafted features) | 0/41 | 0/41 | 4/41 | 6/41 | 11/41 |
| LSTM (from scratch) | 0/41 | 3/41 | 7/41 | 7/41 | 10/41 |
| ST-GCN (from scratch) | 1/41 | 1/41 | 6/41 | 9/41 | 14/41 |
| ST-GCN (fine-tuned from our synthetic model) | 0/41 | 7/41 | 7/41 | 8/41 | 13/41 |
| ST-GCN synthetic only (current model, no real data) | 0/41 | 0/41 | 1/41 | 1/41 | 2/41 |
| STG-NF pretrained (ShanghaiTech), no PoseLift training | 0/41 | 2/41 | 2/41 | 6/41 | 10/41 |
| STG-NF fine-tuned, normal only (paper protocol) | 0/41 | 0/41 | 1/41 | 6/41 | 10/41 |
| STG-NF fine-tuned, supervised | 0/41 | 0/41 | 0/41 | 6/41 | 14/41 |
| Ensemble: ST-GCN fine-tuned + STG-NF pretrained | 0/41 | 2/41 | 3/41 | 6/41 | 12/41 |

Deployed ST-GCN: 502,683 parameters, 5.21 ms per window in NumPy (1 core), 3.63 ms in PyTorch.
