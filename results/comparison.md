# Classical vs deep learning

| Method | Clips | Accuracy | Macro F1 | False alarm rate | False staff alerts | Conceal recall | FPS | Hardware |
|---|---|---|---|---|---|---|---|---|
| Classical (MOG2 + Canny + HOG + rules) | 9 | 55.6% | 0.500 | 0.0% | 16.7% | 0.0% | 102.0 | x86_64 |
| YOLOv8 + ByteTrack + rules [yolov8n.pt] | 9 | 33.3% | 0.167 | 0.0% | 0.0% | 0.0% | 29.5 | CPU (x86_64) |
| YOLOv8 + ByteTrack + MediaPipe + random forest [rf.pkl] | 36 | 72.2% | 0.717 | 8.3% | 33.3% | 83.3% | n/a (no video) | synthetic data |
| YOLOv8 + ByteTrack + MediaPipe + LSTM [lstm.pt] | 36 | 72.2% | 0.725 | 16.7% | 33.3% | 83.3% | n/a (no video) | synthetic data |
| YOLOv8 + ByteTrack + MediaPipe + LSTM (keypoints only) [lstm_nocontext.pt] | 36 | 80.6% | 0.802 | 41.7% | 4.2% | 83.3% | n/a (no video) | synthetic data |

Run every method on the same clips and splits. FPS depends on the machine: compare methods on the same hardware, or report both.
