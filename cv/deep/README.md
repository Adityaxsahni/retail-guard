# Step 4: Deep detection and tracking (YOLOv8 + ByteTrack)

Finds **people**, **products** and **bags** in each frame with a fine-tuned
YOLOv8, gives every person a **temporary ID** with ByteTrack, and turns the
tracks into **pick** and **conceal** events and a temporary virtual cart per
person. Clip-level results are logged in exactly the same format as the
classical baseline (`cv/classical`), so the Step 9 table lines up.

No face is detected, cropped, embedded or stored. ByteTrack links boxes by
position and motion only (Kalman filter + IoU). IDs restart at 1 for every
video. Saved overlay videos blur the top of every person box.

## Files

| File | What it does |
|---|---|
| `config.py` | Every setting. Hand-picked numbers are marked `GUESS` |
| `detector.py` | YOLOv8 per frame, two ByteTrack trackers (people, products) so a product box can never take a person's ID |
| `interactions.py` | Held / pick / vanish-on-body (conceal) logic and the temporary cart per person |
| `pipeline.py` | Runs a clip, times each stage, draws the overlay with heads blurred |
| `track.py` | Try it on one video or a webcam |
| `evaluate.py` | Labelled clips in, `metrics.md` / `metrics.json` / `per_clip.csv` out (same as classical) |
| `rules.py` | Clip rules + grid search on the train split |
| `prepare_data.py` | Builds the YOLO training sets (product stage, then final 3-class set) |
| `train.py` | Fine-tunes YOLOv8, writes `detect_metrics.md` (mAP per class, ms per image) |
| `../compare.py` | Puts classical and deep results in one table |
| `../../notebooks/step4_colab.ipynb` | All of the above on a free Colab T4 GPU |
| `../../tests/test_deep_interactions.py` | Checks the pick / conceal logic on hand-made tracks |

## Run it

From the repo root. `pip install -r requirements.txt` in one command so the
`opencv-python<5` pin holds (installing `ultralytics` on its own can pull OpenCV 5).

```bash
# 0. try the stock COCO model on any video (no training needed)
python -m cv.deep.track --video path/to/clip.mp4

# 1. zero-shot row for the report (COCO objects stand in for products)
python -m cv.deep.evaluate --out results/deep_coco --fit --vis 3

# 2. stage 1: product detector on a SKU-110K subset (GPU, see the Colab notebook)
python scripts/download_datasets.py sku110k
python -m cv.deep.prepare_data product --sku data/raw/SKU-110K --train 2000 --val 300
python -m cv.deep.train --data data/processed/det_product/data.yaml --name product --epochs 30

# 3. stage 2: person + product + bag detector
python -m cv.deep.prepare_data final --sku data/processed/det_product \
    --teacher yolov8m.pt --product-teacher runs/detect/product/weights/best.pt --preview 20
python -m cv.deep.train --data data/processed/det/data.yaml --name drishticart --epochs 50

# 4. clip-level results with the fine-tuned model, then the comparison table
python -m cv.deep.evaluate --weights runs/detect/drishticart/weights/best.pt --out results/deep --fit --vis 5
python -m cv.compare results/classical results/deep_coco results/deep
```

No GPU at home? Upload `drishticart-step1-4.zip` to Google Drive and open
`notebooks/step4_colab.ipynb` in Colab (Runtime > T4 GPU). It saves datasets,
weights and results to Drive so a disconnect loses nothing, and has a resume
line for each training run.

## Why two training stages

No public dataset labels both people and products in store CCTV:

* **SKU-110K** has hand-labelled products on shelves, but no people labels.
* **COCO** (what `yolov8n.pt` was trained on) has people and bags, but no
  "product" class.
* Your **CCTV clips** have neither.

So stage 1 learns products from SKU-110K. Stage 2 builds one 3-class set where
missing labels are filled in by "teacher" models: COCO `yolov8m` labels people
and bags, the stage-1 model labels products in your CCTV frames. This is
pseudo-labelling (teacher-student training). It is fast, but teacher mistakes
become training labels, so look at the `--preview` images and, if you have
time, correct 100-200 CCTV frames by hand in CVAT or Label Studio (export
"YOLO 1.1" with classes person, product, bag) and pass them with `--extra`.

Only train and val videos are used for detector frames. Test-split videos stay
unseen, so the clip test accuracy is honest.

GUESS: the `bag` class is an addition to the plan (COCO already knows
backpack, handbag and suitcase). It lets the conceal rule count "product went
into a bag next to the person". Drop it from `NAME_MAP` in `config.py` if you
want exactly person + product.

## How tracks become pick / conceal

For each frame:

1. **Held**: a product is held by a person when at least 50% of its box is
   inside the person's box (widened 15% each side for the arms), the product is
   at most a quarter of the person's size, and it has moved at least 10% of the
   person's height from where it was first seen. Shelf items behind a customer
   overlap the box too, but they do not move.
2. **Pick**: a product held for `pick_held_s` (0.5 s) or more. It goes into that
   person's temporary cart (`carts.json`, the hook for Step 6).
3. **Conceal**: a held product whose track disappears while on the person's
   body (or inside a bag touching them), with the person still in view 0.6 s
   later, and no product reappearing within 1 s nearby (that would be an ID
   switch or the hand moving in front of it).
4. **Put back** (added in Step 6): a picked product seen for `putback_s` (1 s)
   not held and off the picker's body is back on a shelf. A `putback` event is
   written and the item leaves the cart; it can be picked again. Clip labels
   do not change (a put-back clip is still `pick`).

Per clip, the same shape of rules as the classical baseline:

```
if person seen in < min_person_frac of frames         -> normal
elif any conceal vanish with held time >= conceal_held_s -> conceal
elif longest held time >= pick_held_s                  -> pick
else                                                   -> normal
```

`--fit` grid-searches the three thresholds on the train split (best macro F1,
ties broken by fewer false alarms, then fewer false staff alerts).

## Metrics

Clip level (`evaluate.py`): accuracy, macro F1, false alarm rate, false staff
alerts, conceal recall, FPS and ms per stage (decode, detect, track, logic),
defined exactly as in `cv/classical/README.md`.

Detector level (`train.py`): precision, recall, mAP@0.5 and mAP@0.5:0.95 per
class, ms per image. Val labels partly come from teachers, so these are
optimistic unless you validate on a hand-checked set.

## Test results so far (sandbox, no real data)

* The pick / conceal logic passes 6 hand-made scenarios
  (`python tests/test_deep_interactions.py`): browsing past a shelf item,
  pick kept visible, conceal on the body, walking out of frame with the item
  (not conceal), putting it back (pick), and a product ID switch (not conceal).
* The whole chain (prepare product set, train 1 epoch, prepare final set with
  teachers, train 1 epoch, validate, track) ran end to end on CPU with tiny
  stand-in data (8 COCO images posing as SKU-110K, 2 public demo videos).
* Stock `yolov8n.pt` + ByteTrack on a 640x360 crowd video: about 16 FPS on the
  sandbox CPU (detect about 55 ms per frame, tracking about 3 ms). Expect
  well over 100 FPS on a Colab T4 with `--half`.
* On the cartoon clips from `cv.classical.make_synthetic` the COCO model sees
  the person but no product, so every clip is called normal. That is expected
  and says nothing about real accuracy.

No real accuracy numbers exist yet: they need the Step 2 clips and a GPU run.

## Known limits (good material for the report)

* SKU-110K shows dense, front-facing shelves; CCTV sees products from above, in
  hands, small and blurred. Expect the product class to be the weak one until
  some of your own frames are labelled.
* ByteTrack uses no appearance, so two customers crossing can swap IDs, and a
  person who leaves and comes back gets a new ID. That is the privacy trade-off.
* "Vanished on the body" also fires when a hand or shelf hides the product for
  over a second. Step 5 (hand keypoints + LSTM) is meant to fix this.
* The detector only says "product", not which product. Matching to the bill
  is Step 7 (names) and Step 6 (counts).
* Per-clip labels, as in the baseline: a long clip with several actions gets one label.
