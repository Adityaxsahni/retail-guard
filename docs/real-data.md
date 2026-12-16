# Real data: PoseLift and pretrained models

Until v2.1 the ST-GCN was trained only on synthetic stick figures. It is now fine-tuned on **real store CCTV**
and compared with a **pretrained state-of-the-art model (STG-NF)** on the same videos. This page says what was
searched, what was used and what the numbers mean.

## What was searched

| Source | Found | Used? | Why |
|---|---|---|---|
| Hugging Face models | ~20 "shoplifting" models, mostly VideoMAE / ViViT fine-tuned on DCSASS or UCF-Crime clips (e.g. `Abdullah1/videomae-base-finetuned-kinetics-finetuned-dcsass-shoplifting-subset`), a few YOLO / Keras ones | No | RGB video models with ~86 M parameters: they need the raw video (PoseLift has none, by design) and a GPU; they cannot run on the 0.1-CPU server and look at faces, which our privacy design avoids |
| Hugging Face skeleton models | a handful of ST-GCN checkpoints for sign language / traffic | No | not human actions in shops |
| Kaggle / UCF-Crime / DCSASS | RGB shoplifting clips (mostly staged or low quality) | No | would need YOLOv8-pose extraction of thousands of videos and a Kaggle token; PoseLift is real CCTV and already pose |
| **PoseLift** (WACV 2025, [GitHub](https://github.com/TeCSAR-UNCC/PoseLift)) | real ceiling CCTV of a US store, released only as COCO-17 poses + per-frame labels | **Yes** | same skeleton (COCO-17) and frame rate (15 fps) as our edge pipeline; no faces; real shoplifting |
| RetailS (IEEE IoT-J 2026, [GitHub](https://github.com/TeCSAR-UNCC/RetailS)) | same store, 20 M normal frames | Not yet | very large download; a next step for normal-behaviour data |
| **STG-NF** (ICCV 2023, [GitHub](https://github.com/orhir/STG-NF)) | normalizing-flow pose anomaly model with pretrained checkpoints; best published model on PoseLift | **Yes**, as a pretrained comparison | ~6 000 parameters, pose-only |

## PoseLift

151 videos from six cameras (104 normal "Train" videos, 47 "Test" videos of which 41 contain shoplifting:
items into pockets, bags, under shirts, into trousers), 107 minutes at 15 fps, 644 person tracks.
Frame labels say *that* someone is shoplifting, not *who*: windows where several people share a labelled frame are
not used for training (they are still scored). Two format details are not in its README: keypoints are stored
as (y, x, confidence), and the frame dictionaries start at 0 per video. `edge/poselift.py` handles both and reads
the pickles with an unpickler that only accepts NumPy arrays (a third-party pickle can otherwise run code).

```bash
# 1. https://drive.google.com/drive/folders/1aEkENZlVE4ZvF_BZXV1VJOwuiXQq6trn -> Pickle_files -> Download all
#    unzip to data/raw/poselift/Pickle_files/{Train,Test,GT}
python -m edge.train_real          # 5-fold CV of rules / RF / LSTM / ST-GCN + final model (~1.5 h on 4 CPU cores)
bash scripts/get_stgnf.sh          # STG-NF code + pretrained checkpoints into third_party/ (CC BY-NC 4.0)
python -m edge.compare_real        # adds STG-NF and the ensemble, writes results/real_poselift/table.md
python -m edge.stgnf               # STG-NF on the paper's own split (train on Train, AUC on Test)
python scripts/check_sim_alerts.py models/stgcn_sim.npz models/stgcn.npz   # simulated store: sim vs real model
```

## Protocol

* **5-fold cross-validation by video**, stratified so each fold has shoplifting videos. A video's windows are
  never in both training and test; every video is tested once by a model that never saw it.
* Windows: 30 frames (2 s), the same input the live detector uses. Clips shorter than 2 s (PoseLift cuts many
  shoplifting clips tight) are padded with the last pose.
* Training mix: real NORMAL and CONCEALMENT windows plus a small replay of synthetic windows (300 per class), so
  the model keeps a DAMAGE class (PoseLift has none) and still recognises the simulated store's actors.
  Class-weighted loss; ST-GCN fine-tuned from the previous synthetic model at learning rate 5e-4.
* **Window metrics** use only unambiguous windows: normal = no labelled frame; shoplifting = at least half the
  frames labelled and one person in view.
* **Frame AUC-ROC** on the 47 PoseLift Test videos (frame score = highest score of anyone in view), the metric of
  the PoseLift paper.
* **What staff would see**: the live detector rule replayed per person (a window every 0.4 s, alert when 2 of the
  last 3 are over the threshold, 30 s cooldown; one window is enough for a track that only ever has one).
  An alert in a labelled stretch (or up to 2 s after) catches that video; any other alert is a false alert,
  counted per hour of normal footage (1.76 h in total).

## Results

Full table: [Evaluation](reference/evaluation.md) (generated from `results/real_poselift/table.md`).

| Method | Balanced acc. | Conceal recall | False alarm rate | Frame AUC | Caught at <= 5 false alerts/h |
|---|---|---|---|---|---|
| Classical rules | 48.5% | 8.5% | 11.5% | 0.491 | 0/41 |
| Random forest (40 features) | 51.2% | 2.7% | 0.3% | 0.724 | 0/41 |
| LSTM | 63.7% | 38.4% | 15.1% | 0.720 | 3/41 |
| ST-GCN from scratch | 64.3% | 37.0% | 8.5% | 0.742 | 1/41 |
| **ST-GCN fine-tuned (deployed)** | **69.6%** | **44.6%** | **5.5%** | 0.711 | **7/41** |
| ST-GCN synthetic only (before) | 43.2% | 15.2% | 65.4% | 0.619 | 0/41 |
| STG-NF pretrained, no PoseLift data | - | - | - | **0.785** | 2/41 |
| STG-NF fine-tuned (paper protocol) | - | - | - | 0.763 | 0/41 |
| Ensemble ST-GCN + STG-NF | - | - | - | 0.759 | 2/41 |

What this says:

1. **The synthetic-only model does not work on real footage**: it called 65% of normal windows suspicious and
   was worse than chance at telling them apart (window AUC 0.41). This is the honest "before".
2. **Fine-tuning on real data fixes most of that**: false alarm rate 65% -> 5.5%, conceal recall 15% -> 45%,
   balanced accuracy 43% -> 70%. Starting from the synthetic model beats training from scratch on every
   decision metric (it is a better-calibrated classifier), though scratch has a slightly higher AUC.
3. **The pretrained STG-NF has the best ranking quality** (frame AUC 0.785, above the 0.675 the PoseLift
   authors report for it, because our preprocessing differs: we fill missing joints and score per person).
   Fine-tuning it on PoseLift's ~100 normal videos made it slightly worse (0.763).
4. **Deep beats classical on real data too**: the hand-written rules are at chance; the random forest ranks
   reasonably but its decisions almost never flag anyone.
5. **At an alert rate a shop can live with, pose alone catches few thefts.** With at most ~3 false alerts per
   hour the deployed ST-GCN caught 7 of 41 shoplifting videos (threshold ~0.95); at ~33 false alerts per hour
   (threshold 0.7, the old default) it caught 10. Concealing a small item from a high ceiling camera often moves
   the body very little. This is why the system **holds the checkout for a person to check, never accuses,
   and combines the pose alert with the cart-vs-bill mismatch**.

Why ST-GCN is deployed and STG-NF is not: at the same alert budget the fine-tuned ST-GCN catches the most, it
also gives the DAMAGE class, and it already runs in NumPy on the server (`models/stgcn.npz`). STG-NF ranks
better overall but its best catches are at alert rates too high for a shop; the ensemble did not help at low
alert rates either. STG-NF stays an offline comparison (and its licence is non-commercial).

## Two models: real cameras and the simulated store

`models/stgcn.pt` / `.npz` (real-data model) is the default for real cameras (`python -m edge.worker --camera ...`).
The hosted store runs **simulated** cameras with cartoon shoppers whose skeletons come from the same programs as
the synthetic training data. The real-data model does not transfer back to them
(`scripts/check_sim_alerts.py`, 6 min x 3 cameras, 4 scripted customers of each kind):

| Model on the simulated store | threshold | conceal caught | damage caught | false alerts on scripted normal / phone-to-pocket | background shopper alerts |
|---|---|---|---|---|---|
| synthetic `stgcn_sim.npz` | 0.85 | 4/4 | 4/4 | 0/4, 0/4 | 3 |
| real-data `stgcn.npz` | 0.85 | 4/4 | 4/4 | 4/4, 4/4 | 13 |
| real-data `stgcn.npz` | 0.93 | 0/4 | 4/4 | 0/4, 2/4 | 7 |

Fine-tuning with four times more synthetic replay (1 200 windows per class) did not fix this either. So the
simulated cameras (`python -m edge.worker --sim`, `server/live.py`) use `models/stgcn_sim.*` and real cameras use
the real-data model. This is a domain gap in both directions: a model is only trustworthy on footage like its
training data.

## Recommended thresholds

For real cameras set **Settings -> threshold.CONCEALMENT = 0.95** (about 3 false alerts per hour in PoseLift's
store, 17% of thefts flagged by pose alone). 0.70 (the shipped default) flags more but at ~33 false alerts per
hour. The hosted demo store keeps its own thresholds for the simulated cameras (see `server/live.py`).
These figures come from one US store's cameras; re-check on your own store before relying on them.

## Limits of this evaluation

* One store, six ceiling cameras, 41 shoplifting clips: small. Confidence intervals are wide (7/41 could easily be
  4/41 or 11/41 on another sample).
* PoseLift poses come from HRNet; our edge uses YOLOv8-pose. Same skeleton and frame rate, slightly different
  noise. PoseLift also interpolated and smoothed missing poses; live poses are rawer.
* DAMAGE is still learned only from synthetic data.
* Labels are per frame, not per person, so a bystander's alert during a theft counts as a catch.
