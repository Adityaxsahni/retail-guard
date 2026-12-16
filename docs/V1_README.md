# DrishtiCart (Smart Retail Guard)

Low-cost shoplifting and unscanned-item detection for small stores using ordinary CCTV.
The system flags, staff decide: no face storage, no automatic action (DPDP Act 2023).

This repo currently holds **Step 1 (setup)**, **Step 2 (data)**, **Step 3 (classical baseline,
`cv/classical/`)**, **Step 4 (YOLOv8 + ByteTrack, `cv/deep/`)**, **Step 5 (MediaPipe
keypoints + LSTM action recognition, `cv/action/`)**, **Step 6 (virtual cart
and billing check, `backend/cart/`)**, **Step 7 (NLP: product-name matching, alert
text, plain-language search, `nlp/`)** and **Step 8 (web app: FastAPI backend
`backend/app/` + React staff dashboard `frontend/`)** of the 8-week plan.

## Folder structure

```
configs/datasets.yaml   where each public dataset comes from and how its classes map to ours
scripts/                Step 1-2 tools (download, record, label, build manifest)
data/raw/               downloaded public datasets           (git-ignored)
data/own_clips/         clips you record yourselves          (git-ignored)
data/labels/            own_clips.csv, your labels           (committed)
data/processed/         manifest.csv and later frames/poses  (git-ignored)
cv/                     Steps 3-5: classical baseline, YOLOv8 + ByteTrack, pose + LSTM
notebooks/              step4_colab.ipynb, step5_colab.ipynb: training on a free Colab GPU
tests/                  quick checks (python -m pytest tests -q)
nlp/                    Step 7: product-name matching, alert text, plain-language search
backend/cart/           Step 6: virtual cart per customer id, bills, silent alerts (PostgreSQL or SQLite)
backend/app/            Step 8: FastAPI API, live alerts (SSE), clips, demo
docker-compose.yml      PostgreSQL 16 for Step 6 (optional: SQLite works without it)
frontend/               Step 8: React staff dashboard (dist/ = built copy, no Node needed to run)
docs/                   LABELING.md and, later, the report
setup_check.py          verifies the Step 1 install
```

## Step 1: setup

Use Python 3.10 or 3.11 (MediaPipe often has no wheels for the newest Python).

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
# 1) PyTorch for your machine, see https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # CPU example
# 2) everything else
pip install -r requirements.txt
python setup_check.py
```

No GPU? Do Steps 1-3 locally and train Steps 4-5 on Google Colab or Kaggle Notebooks (free GPU).
On Colab, replace `opencv-python` with `opencv-python-headless`.

## Step 2: data

### 2a. Public datasets

Set up a Kaggle API token first (instructions at the top of `scripts/download_datasets.py`).

```bash
python scripts/download_datasets.py --list
python scripts/download_datasets.py shoplifting_kaggle ucf_crime_shoplifting
python scripts/download_datasets.py sku110k        # ~13.6 GB, better on Colab/Kaggle
```

| Name | What | Used for | Our labels |
|---|---|---|---|
| shoplifting_kaggle | CCTV shoplifting clips/images (Kaggle) | Steps 3-5 | normal, conceal |
| ucf_crime_shoplifting | UCF-Crime Shoplifting class (via the DCSASS Kaggle repack) | Steps 3, 5 | normal, conceal |
| sku110k | Dense shelf product boxes | Step 4 product detector | detection only |
| mnnit_shoplifting (optional) | Indian store CCTV, MNNIT Allahabad, manual download | Steps 3, 5 | normal, conceal |

After downloading, open each folder once and check that the `label_map` keywords in
`configs/datasets.yaml` match the real folder names.

### 2b. Your own clips (50-100)

```bash
python scripts/record_clips.py --scenario normal_buy   --camera cam1_top
python scripts/record_clips.py --scenario pick_putback --camera cam1_top
python scripts/record_clips.py --scenario hide_bag     --camera cam1_top
```

Rough target: 30 normal_buy, 30 pick_putback, 30 hide_bag/hide_pocket, from 2 camera angles,
3+ different people, varied lighting. Only film people who agreed to it.

### 2c. Label them

```bash
python scripts/label_clips.py gui --by PG     # player with keys; see docs/LABELING.md
python scripts/label_clips.py validate
python scripts/label_clips.py stats
```

### 2d. Build one training table

```bash
python scripts/build_manifest.py
```

Writes `data/processed/manifest.csv` with a train/val/test split that keeps each recording in one split.

## Step 3: classical baseline

See `cv/classical/README.md`.

## Step 4: YOLOv8 + ByteTrack

See `cv/deep/README.md`. Quick try with the stock COCO model:

```bash
python -m cv.deep.track --video path/to/clip.mp4
```

Training runs on a GPU: open `notebooks/step4_colab.ipynb` in Google Colab.

## Step 5: action recognition (pick / conceal / normal)

See `cv/action/README.md`. Short version:

```bash
python -m cv.action.extract                 # keypoints for every labelled clip (slow, once)
python -m cv.action.train                   # LSTM + random forest (seconds to minutes)
python -m cv.action.evaluate --model runs/action/lstm.pt
python -m cv.action.live --video path/to/clip.mp4
```

Colab: `notebooks/step5_colab.ipynb`.

## Step 6: virtual cart and billing check

See `backend/cart/README.md`. Short version:

```bash
python -m backend.cart.demo                  # made-up shop, SQLite, no video needed
python -m backend.cart.staff list            # pending silent alerts
docker compose up -d db                      # optional: PostgreSQL instead of SQLite
export DRISHTICART_DB=postgresql+psycopg://drishti:drishti@localhost:5432/drishticart
python -m backend.cart.run results/action_live/<video> --bills bills.csv --start "2026-12-15 17:40:00" \
    --counter-zone 0.65,0.3,1,1
```

## Step 7: NLP (product names, alert text, plain-language search)

See `nlp/README.md`. Short version (offline, CPU only):

```bash
python -m nlp.demo                                   # NER, matcher comparison, alerts, questions
python -m nlp.ask "unscanned items today"            # also Hinglish: "kal shaam kitne alert aaye"
python -m nlp.report 3                               # incident report for alert 3
python -m backend.cart.run ... --matcher fuzzy --alert-lang hi   # Step 6 with Step 7 matching and Hindi alerts
python -m nlp.evaluate                               # results/nlp/metrics.md
```

## Step 8: web app (staff dashboard)

See `backend/app/README.md`. Short version (no camera, no Node.js, no database server):

```bash
python -m backend.app.demo              # demo alerts with cartoon CCTV clips (heads blurred)
python -m backend.app.serve --open      # http://127.0.0.1:8000: live alerts, clip, Approve / Dismiss, search
python -m backend.app.demo --live 30    # 2nd terminal: a new alert every 30 s, to show live updates
```


## Step 9: testing, comparison table, demo

```bash
bash scripts/step9_synthetic.sh        # stand-in table, about 5 min on a 4-core CPU -> results/comparison.md
```

The stand-in numbers (cartoon clips, synthetic keypoints) only show the pipeline runs end to end.
For the real table, run each `evaluate` on your labelled clips and then
`python -m cv.compare results/classical results/deep_coco results/deep results/action_rf results/action_lstm results/action_lstm_nocontext`
(full command list in `docs/STEP9.md`). Demo video script and live demo checklist: `docs/DEMO.md`.
