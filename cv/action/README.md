# Step 5: Action recognition (MediaPipe keypoints + LSTM)

Step 4 knows **where** each customer is (temporary ByteTrack ID) and roughly
when a product box is held or vanishes. Step 5 looks at **how the body moves**:
it finds body keypoints for every tracked customer with MediaPipe, and a small
LSTM reads 2 seconds of hand and arm movement at a time and says **normal**,
**pick** or **conceal**. A random forest on the same windows is trained
alongside as the "simple classifier" of the plan, so the report gets a fair
middle row between the classical rules and the LSTM.

The output per clip uses the same three labels and the same metrics as Steps
3 and 4, so `python -m cv.compare` puts every method in one table.

## Privacy

* MediaPipe returns 33 points; points 0-10 are on the face (nose, eyes, ears,
  mouth). They are thrown away in `pose.py` the moment MediaPipe returns them.
  Only shoulders, arms, hands, hips and legs (22 points) are kept.
* The keypoint cache holds numbers only: temporary track ID, 22 points, person
  box, nearest bag box, a "holding a product" flag. No image or crop is saved.
* IDs restart at 1 for every video; nothing links a customer across visits.
* A CONCEAL result is a **silent alert for staff to check**, worded "possible
  conceal". Nothing is decided or done automatically.

## Files

| File | What it does |
|---|---|
| `config.py` | Every setting. Hand-picked numbers are marked `GUESS` |
| `pose.py` | MediaPipe Pose Landmarker (Tasks API) on a crop of each person box; face points dropped |
| `stream.py` | Per frame: Step 4 detector + tracker + interactions, then pose for each customer 15 times a second |
| `extract.py` | Labelled clips -> one `.npz` of keypoints per clip (the slow part, runs once, resumable) |
| `features.py` | Keypoints -> 83 numbers per step (body-relative points, hand-to-pocket distances, wrist speed, Step 4 context) and 2 s windows |
| `models.py` | The LSTM and the random forest (window statistics) |
| `dataset.py` | Splits, training windows, window probabilities -> one clip label |
| `train.py` | Trains both models, picks the best epoch and the clip thresholds on val |
| `evaluate.py` | `metrics.md` / `metrics.json` / `per_clip.csv`, same format as Steps 3 and 4 |
| `live.py` | One video or a webcam: live label per customer, events, overlay video |
| `make_synthetic.py` | Fake stick-figure keypoints to test the code before real clips exist |
| `../../notebooks/step5_colab.ipynb` | All of the above on a free Colab T4 GPU |
| `../../tests/test_action.py` | Feature, mirror, window and end-to-end checks (no video needed) |

## Run it

From the repo root, after `pip install -r requirements.txt` (one command, so the
OpenCV `<5` pins hold; MediaPipe 1.x pulls `opencv-contrib-python`, which is
pinned too). The Pose Landmarker model (`pose_landmarker_lite.task`, about
6 MB) downloads into `models/` on first use. On a Linux server without a
desktop, MediaPipe needs `sudo apt-get install -y libegl1 libgles2`.

```bash
# 1. keypoints for every clip in data/processed/manifest.csv (slow: detector + pose)
python -m cv.action.extract --weights runs/detect/drishticart/weights/best.pt --device 0
#    (no fine-tuned detector yet? leave out --weights: stock yolov8n.pt finds people fine)

# 2. train the LSTM and the random forest (+ a keypoints-only LSTM for the ablation row)
python -m cv.action.train
python -m cv.action.train --model lstm --no-context

# 3. test-split numbers, same format as Steps 3 and 4, and the comparison table
python -m cv.action.evaluate --model runs/action/rf.pkl            --out results/action_rf
python -m cv.action.evaluate --model runs/action/lstm.pt           --out results/action_lstm
python -m cv.action.evaluate --model runs/action/lstm_nocontext.pt --out results/action_lstm_nocontext
python -m cv.compare results/classical results/deep results/action_rf results/action_lstm results/action_lstm_nocontext

# 4. live on one video (or --video 0 --show for a webcam)
python -m cv.action.live --video data/own_clips/hide_bag_cam1_top_20261212_004.mp4
```

Before any real clips exist, check the code with fake data:

```bash
python -m cv.action.make_synthetic --out data/processed/keypoints_synth
python -m cv.action.train --cache data/processed/keypoints_synth --out runs/action_synth
python -m cv.action.evaluate --model runs/action_synth/lstm.pt --out results/action_synth_lstm
python tests/test_action.py
```

## How it works

**Keypoints.** Each person box is grown 15% (arms, bag), cropped, upscaled to
at least 256 px high and passed to MediaPipe Pose Landmarker (`lite` model,
one person per crop). This runs about 15 times a second, not on every frame.
People under 48 px high are skipped: too small for a useful pose.

**Features per step (83).** All points are moved so the hips are at (0, 0) and
divided by the person's height, so where the person stands and how far they
are from the camera do not matter. Then, for each hand: distance from wrist to
the same-side hip (pocket), to the middle of the torso (waist, inside a
jacket), wrist height above the shoulders (reaching a shelf), sideways reach,
and wrist speed. Plus the visibility of every point and a "pose found" flag.
With context on (default), 4 Step 4 signals are added: holding a tracked
product, a bag next to the person, left / right wrist inside that bag box.

**Windows.** 2 s windows (30 steps), a new one every 1/3 s. Gaps up to 0.5 s
(person hidden by a shelf) are filled with the last pose; longer gaps split
the track.

**Training labels.** A clip label (from `own_clips.csv` / the manifest) is
given to the windows of the person it is about: the track with the most steps
where a wrist is far from the torso (taking something means reaching), then
the one seen longest. Other people in a pick / conceal clip are left out,
because we do not know what they did. In a normal clip every person is normal.
Mirror copies (left hand <-> right hand) and small keypoint jitter are added
during LSTM training.

**LSTM.** 2 layers, 64 units, dropout 0.3; the last state and the average over
time go to a linear layer with 3 outputs. Class-weighted cross entropy,
AdamW, up to 60 epochs, the epoch with the best val macro F1 (per window) is
kept, early stop after 12 epochs without gain.

**Random forest.** 300 trees on mean, spread, min, max and last-minus-first
of every feature in the window. It knows how far and how fast the hands went
but not in which order: the comparison with the LSTM shows whether order helps.

**Clip label.** Window probabilities are averaged over 3 neighbours. A clip is
`conceal` if any person reaches P(conceal) >= `conceal_p`, else `pick` if any
person reaches P(pick) >= `pick_p`, else `normal`. The two thresholds are
grid-searched on the val clips (best macro F1, ties to fewer false alarms,
then fewer false staff alerts). If the manifest has no val split, 20% of the
train clips per label are held out for this.

**Live.** `live.py` keeps the last 2 s of keypoints per customer, classifies
every pose step, and writes an event the first time a customer reaches PICK
or CONCEAL. `events.csv` also carries Step 4's track events, so Step 6 can use
both: Step 4 says which product track, Step 5 says what the hands did.

## Metrics

Clip level, defined exactly as in `cv/classical/README.md`: accuracy, macro F1,
false alarm rate (normal clips flagged), false staff alerts (non-theft clips
called conceal), conceal recall, FPS and ms per stage (decode, detect, track,
logic, pose, classify). `metrics.md` also gives window-level accuracy, and
`per_clip.csv` says which temporary customer ID and what second triggered the
decision (input for the Step 7 alert text).

## Test results so far (sandbox, no real data)

* `tests/test_action.py` passes: features do not change when the person moves
  or is further away, hand at pocket is closer to the hip than at rest or on
  the shelf, a missing pose does not crash, the mirror swaps hands correctly,
  windows pad short tracks, and the whole chain runs on fake clips.
* **Real video, pose and tracking**: on OpenCV's public `vtest.avi` (people
  walking, 768x576, people 30-120 px tall) MediaPipe found a pose for 376 of
  416 person-steps (90%) and the skeletons sit on the right people
  (overlay checked). Whole pipeline about 6.5 FPS on the sandbox CPU with
  4-5 people in view: detect about 35 ms, pose about 105 ms per frame (about
  20-25 ms per person), classify about 10 ms. Pose is the slow stage; on
  Colab with `--device 0` the detector gets much faster, MediaPipe stays on CPU.
* **Fake stick-figure clips** (180 clips, 36 test), results in
  `results/action_synthetic_*`:

| Method | Accuracy | Macro F1 | False alarm rate | False staff alerts | Conceal recall |
|---|---|---|---|---|---|
| Random forest (window statistics) | 72.2% | 0.717 | 8.3% | 33.3% | 83.3% |
| LSTM (keypoints + Step 4 context) | 72.2% | 0.725 | 16.7% | 33.3% | 83.3% |
| LSTM (keypoints only) | 80.6% | 0.802 | 41.7% | 4.2% | 83.3% |

  These only prove the code learns something. The fake clips are made hard on
  purpose (taking a phone out of a pocket looks like hiding, a noisy
  "holding" flag), 36 test clips is too few to rank methods, and the FPS in
  those files is meaningless (no detector or pose ran).
* The model trained on fake clips calls ordinary walking people "conceal"
  on the real `vtest.avi` video. Expected: stick figures are not real bodies.
  **Train only on real clips** (your own recordings + the public shoplifting
  sets) before trusting any number.

No real accuracy numbers exist yet: they need the Step 2 clips.

## Known limits (good material for the report)

* **Labels are per clip, not per moment.** A 6 s conceal clip has 2 s of
  walking before the hiding; those windows still get the conceal label. Clip
  results are fine; window accuracy looks lower than it is. Tight start / end
  frames in `own_clips.csv` help most.
* **Top-down CCTV** makes poses worse than the side views MediaPipe was trained
  on; hands near the body are often hidden. Try `--pose-model full` if your
  camera is high and people are small. Record some clips from your real
  camera angle.
* **Public datasets** give normal / conceal only (no pick), and the actor in
  long UCF-Crime clips may be far away. Own clips carry the pick class.
* **Hands in pockets for innocent reasons** (phone, wallet) look like hiding.
  The LSTM can only tell them apart from the order (reach to shelf first);
  that is why staff confirm every alert.
* **Crowds**: when two customers overlap, the crop has two bodies and
  MediaPipe picks one; ByteTrack ID swaps (Step 4) split a customer's history.
* MediaPipe runs on CPU in Python. For a real store, run pose only for people
  standing near shelves, or use a lighter model; this is the main speed cost.
