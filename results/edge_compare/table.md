# Keypoint action recognition: classical vs deep

Data: **SYNTHETIC stick-figure keypoints (edge/synth.py), NOT real footage**. 3600 training windows of 30 frames (2 s at 15 fps), classes NORMAL, CONCEALMENT, DAMAGE. CPU: 3 threads, batch 1.


## test (900 windows)

| Method | Accuracy | Macro F1 | False alarm rate | Conceal recall | Damage recall | Latency / window | Windows/s | Params |
|---|---|---|---|---|---|---|---|---|
| Classical rules (hand-written, 2 thresholds) | 67.1% | 0.671 | 16.3% | 50.7% | 67.0% | 0.11 ms | 9188 | 2 |
| Random forest (40 hand-crafted motion features) | 95.8% | 0.958 | 7.3% | 94.7% | 100.0% | 13.61 ms | 73 | 125,680 |
| LSTM (2x96, keypoints) | 94.3% | 0.943 | 9.0% | 92.3% | 99.7% | 0.53 ms | 1883 | 132,003 |
| ST-GCN (COCO-17 graph, 6 blocks) | 98.6% | 0.986 | 3.7% | 99.3% | 100.0% | 3.89 ms | 257 | 502,683 |

## test_noisy (900 windows)

| Method | Accuracy | Macro F1 | False alarm rate | Conceal recall | Damage recall | Latency / window | Windows/s | Params |
|---|---|---|---|---|---|---|---|---|
| Classical rules (hand-written, 2 thresholds) | 36.4% | 0.229 | 98.0% | 7.3% | 100.0% | 0.11 ms | 9188 | 2 |
| Random forest (40 hand-crafted motion features) | 87.4% | 0.871 | 28.3% | 91.3% | 99.3% | 13.61 ms | 73 | 125,680 |
| LSTM (2x96, keypoints) | 90.6% | 0.905 | 17.7% | 91.7% | 97.7% | 0.53 ms | 1883 | 132,003 |
| ST-GCN (COCO-17 graph, 6 blocks) | 96.3% | 0.963 | 6.7% | 96.0% | 99.7% | 3.89 ms | 257 | 502,683 |

False alarm rate = share of NORMAL windows called CONCEALMENT or DAMAGE (each one would put a customer's checkout on hold until staff look). `test_noisy` adds 3x keypoint noise and 4x missing joints, closer to what YOLOv8-pose gives on CCTV.

**These numbers are on synthetic stick figures. They show the pipeline works; they say nothing about real shoplifting footage.**
