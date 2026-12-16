#!/usr/bin/env bash
# Step 9: rebuild the classical vs deep table on STAND-IN data (no real clips needed).
# The numbers only show the pipeline runs end to end; they say nothing about real accuracy.
# Run from the repo root with the requirements installed. Takes about 5 minutes on a 4-core CPU.
set -euo pipefail
python -m cv.classical.make_synthetic --out data/synthetic --per-class 10
python -m cv.classical.evaluate --data data/synthetic --out results/step9_classical --fit
python -m cv.deep.evaluate --data data/synthetic --out results/step9_deep_coco --device cpu --fit
python -m cv.action.make_synthetic --out data/processed/keypoints_synth
python -m cv.action.train --cache data/processed/keypoints_synth --out runs/action_synth
python -m cv.action.train --cache data/processed/keypoints_synth --out runs/action_synth --model lstm --no-context
for m in rf.pkl:action_rf lstm.pt:action_lstm lstm_nocontext.pt:action_lstm_nocontext; do
  python -m cv.action.evaluate --cache data/processed/keypoints_synth \
    --model "runs/action_synth/${m%%:*}" --out "results/step9_${m##*:}"
done
python -m cv.compare results/step9_classical results/step9_deep_coco \
  results/step9_action_rf results/step9_action_lstm results/step9_action_lstm_nocontext
