# Step 3: Classical baseline (OpenCV, no deep learning)

This is the comparison baseline for the YOLOv8 + ByteTrack + MediaPipe/LSTM
pipeline (Steps 4 and 5). It labels each clip as **normal**, **pick** or
**conceal** using only classical image processing, and logs accuracy, false
alarm rate and FPS in the same format the deep pipeline should use, so the
Step 9 comparison table can be filled in directly.

## Run it

```bash
pip install "opencv-python>=4.9,<5" numpy   # OpenCV 5 moved HOGDescriptor out of the main package

# 1. Smoke test on cartoon clips (works with no real data)
python -m cv.classical.make_synthetic --out data/synthetic
python -m cv.classical.evaluate --data data/synthetic --out results/classical_synthetic --fit --vis 2

# 2. Real data, after Step 2 (scripts/build_manifest.py) has written
#    data/processed/manifest.csv. It is picked up automatically, segments and
#    train/val/test splits included:
python -m cv.classical.evaluate --out results/classical --fit --vis 5

# Or point it at a folder with data/clips/{normal,pick,conceal}/*.mp4
python -m cv.classical.evaluate --data data/clips --out results/classical --fit
```

Run every command from the repo root.

A plain `--labels` CSV also works (split is optional;
clips without one get a fixed-seed stratified 70/30 split):

```
clip,label,split
clips/own/hide_bag_01.mp4,conceal,test
kaggle/shoplifting/Shoplifting001.mp4,conceal,train
```

Outputs in `--out`:

| File | What it holds |
|---|---|
| `metrics.md` | Ready-to-paste table: accuracy, macro F1, false alarm rate, conceal recall, FPS, confusion matrix, ms per stage |
| `metrics.json` | Same numbers for train / test / all, plus the full config and the thresholds used |
| `per_clip.csv` | One row per clip: label, prediction, FPS and every feature, for error analysis |
| `vis/*.mp4` | Overlay videos: foreground in red, person box (green = HOG, orange = blob), reach zones (blue), pocket zone (magenta) |

## How it works

For every frame:

1. **Filter** (CV Unit 3): resize to 640 px wide, greyscale, 5x5 Gaussian blur.
2. **Segment** (CV Unit 3): MOG2 background subtraction, shadows removed by
   thresholding, then morphological opening and closing to clean the mask.
3. **Edges** (CV Unit 4): Canny edge map. Used to measure how much the shelf
   changed between the start and end of the clip (`scene_edge_change`).
4. **Find the person** (CV Units 4 and 5): HOG descriptor + OpenCV's pre-trained
   linear SVM people detector every 3rd frame, with non-maximum suppression.
   When HOG misses (common on top-down CCTV), fall back to the largest
   foreground blob, merging body parts split by the background, and shrink it
   to the torso with a column projection profile so an outstretched arm sits
   outside the box.
5. **Body zones**: a *reach zone* on each side of the body at shoulder to waist
   height, and a *pocket zone* at the waist. Only frames where the person is
   standing still are scored.
   * reach = share of the reach zone that is foreground (arm out to a shelf)
   * pocket = share of the pocket zone that changed since the last frame
     (frame differencing, i.e. a hand working at a pocket or bag)

Per clip, three hand-written rules decide the label:

```
if person seen in < min_person_frac of frames        -> normal
elif mean pocket motion in the 3 s after a reach > T  -> conceal
elif 95th percentile of reach > R                     -> pick
else                                                  -> normal
```

`--fit` grid-searches R, T and min_person_frac on the **train** split (best
macro F1, ties broken by lower false alarm rate). `metrics.json` reports train,
val and test; `metrics.md` shows the **test** split. No face or identity is used or stored anywhere.

## Metrics, defined

* **Accuracy**: share of clips given the right label (3 classes).
* **False alarm rate**: share of *normal* clips flagged as pick or conceal.
* **False staff alerts**: share of non-theft clips (normal or pick) called
  conceal. This is the one that would wrongly alert staff, so it matters most
  for the privacy and "human decides" story.
* **FPS**: frames processed per second for the whole pipeline, including video
  decoding, on the machine that ran it. Report the CPU next to it.

## Mapping to the syllabus (Image Processing & Computer Vision, 157705)

| Unit | Topic in the syllabus | Where it is used here |
|---|---|---|
| 3 | Filtering, morphology, segmentation | Gaussian blur, MOG2 background subtraction, thresholding, opening and closing, contours, projection profile (`detectors.py`: `preprocess`, `Foreground`) |
| 4 | Edges and features | Canny edges for shelf change; HOG gradient-orientation features (`detectors.py`: `edges`, `HOGPeople`) |
| 5 | Object detection / recognition | HOG + linear SVM sliding-window people detector with NMS; rule-based classifier on hand-crafted features (`detectors.py`, `rules.py`) |

GUESS: the unit numbers come from the mapping in the project notes
(Unit 3 filtering and segmentation, Units 4 and 5 HOG, edges and features).
Check them against your syllabus copy.

## Smoke-test result (cartoon clips, not real data)

18 synthetic clips, 6 test clips, about 110 FPS on the sandbox CPU.
Normal was always right; pick and conceal were confused with each other
(test accuracy 67%). These numbers say only that the code runs end to end.
They mean nothing about real accuracy.

## Known limits (good material for the report)

* HOG was trained on upright pedestrians at eye level. Ceiling CCTV, crowds
  and partial views make it miss, so the blob fallback does most of the work.
* MOG2 slowly absorbs a person who stands still; the learning rate is set low
  (0.001) to delay this, which makes lighting changes linger longer.
* Two people close together merge into one blob, so carts would mix.
* Pick vs conceal is the weak spot: a hand going back to the side after a pick
  looks like pocket motion. Expect the deep pipeline to win most here.
* Rules are per clip, not per event, so a long clip with several actions gets
  one label.
* `scene_edge_change` is logged but not used in the rules yet.

## Values that are guesses

Every hand-picked number is marked `GUESS` in `config.py`: MOG2 history and
threshold, learning rate, minimum blob size, standing-still speed, zone sizes,
the 3 s conceal window and the starting rule thresholds. `--fit` re-tunes only
the three rule thresholds.
