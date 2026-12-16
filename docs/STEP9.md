# Step 9: classical vs deep comparison

## Stand-in results (2026-12-15, 4-core Intel Xeon 2.1 GHz CPU, no GPU)

| Method | Test clips | Accuracy | Macro F1 | False alarm rate | False staff alerts | Conceal recall | FPS |
|---|---|---|---|---|---|---|---|
| Classical (MOG2 + Canny + HOG + rules) | 9 | 55.6% | 0.500 | 0.0% | 16.7% | 0.0% | 102.0 |
| YOLOv8n (COCO) + ByteTrack + rules | 9 | 33.3% | 0.167 | 0.0% | 0.0% | 0.0% | 29.5 |
| Pose + random forest * | 36 | 72.2% | 0.717 | 8.3% | 33.3% | 83.3% | n/a |
| Pose + LSTM * | 36 | 72.2% | 0.725 | 16.7% | 33.3% | 83.3% | n/a |
| Pose + LSTM, keypoints only * | 36 | 80.6% | 0.802 | 41.7% | 4.2% | 83.3% | n/a |

Rows 1-2: the same 30 cartoon clips from `cv.classical.make_synthetic` (9 test).
Rows marked *: 180 synthetic stick-figure keypoint clips from `cv.action.make_synthetic` (36 test);
no video, so no real FPS. **None of these accuracy numbers mean anything about real footage.**
Stock YOLOv8n has no product class, so it calls every cartoon clip normal.

Regenerate: `bash scripts/step9_synthetic.sh`.

## Real results (once own clips are labelled and models trained)

```bash
python scripts/build_manifest.py
python -m cv.classical.evaluate --out results/classical --fit --vis 5
python -m cv.deep.evaluate --out results/deep_coco --fit
python -m cv.deep.evaluate --weights runs/detect/drishticart/weights/best.pt --out results/deep --fit --vis 5
python -m cv.action.extract --weights runs/detect/drishticart/weights/best.pt --device 0
python -m cv.action.train
python -m cv.action.train --model lstm --no-context
python -m cv.action.evaluate --model runs/action/rf.pkl            --out results/action_rf
python -m cv.action.evaluate --model runs/action/lstm.pt           --out results/action_lstm
python -m cv.action.evaluate --model runs/action/lstm_nocontext.pt --out results/action_lstm_nocontext
python -m cv.compare results/classical results/deep_coco results/deep \
    results/action_rf results/action_lstm results/action_lstm_nocontext
python -m nlp.evaluate --pairs your_bill_pairs.csv
```

Run every method on the same clips and splits, and report FPS for the machine you used.
