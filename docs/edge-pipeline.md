# Edge AI pipeline: YOLOv8-pose + ST-GCN

## Pose and tracking

`edge/pose.py` runs **YOLOv8n-pose** (Ultralytics) with **ByteTrack** (`model.track(persist=True)`):
one pass gives each person a box, 17 COCO keypoints with confidences, and a temporary track id.

* Input size 960 px by default: at 640 px far-away people were missed, and a missed person is a head
  that does not get blurred. 640 is faster (`--imgsz 640`).
* People detected with confidence 0.10-0.35 are **blurred but not analysed**; analysis needs >= 0.35, a box
  at least 110 px tall and mean arm/hip joint confidence >= 0.45 (small people give noisy keypoints).
* Edge deployment: `yolo export model=yolov8n-pose.pt format=onnx` (CPU) or `format=engine` (Jetson TensorRT).

## ST-GCN

Yan, Xiong and Lin (AAAI 2018), "Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action
Recognition". Implemented from the paper in `edge/stgcn.py` (no pretrained weights exist for retail actions).

| Part | This project |
|---|---|
| Graph | COCO-17 joints, 18 bones + self loops, centre = nose (mmskeleton COCO layout) |
| Partition | spatial strategy, K = 3: the joint itself, neighbours closer to the centre, neighbours farther |
| Input | (N, C=3, T=30, V=17, M=1): x, y, confidence; centred on the hips, scaled by torso length |
| Blocks | 6 ST-GCN blocks, widths 32-32-64-64-128-128, temporal kernel 9, stride 2 at blocks 3 and 5, residuals |
| Edge importance | learnable mask per block on the adjacency |
| Head | global average pool -> 1x1 conv -> 3 classes (NORMAL, CONCEALMENT, DAMAGE) |
| Size / speed | 0.50 M parameters, ~4 ms per window on a 3-thread laptop CPU (batch 1) |
| Training | AdamW, one-cycle LR 2e-3, 20 epochs, label smoothing 0.05, rotation/scale/jitter augmentation |

Graph convolution per block: $X' = \sum_{k=1}^{K} \Lambda_k^{-1/2} (A_k \odot M_k) \Lambda_k^{-1/2} X W_k$, then a
9x1 temporal convolution, batch norm, ReLU and a residual connection.

## Training data: synthetic pre-training, then real footage

No public dataset has garment-tearing skeletons, and the only real shoplifting skeleton set (PoseLift) is small.
So ST-GCN is first trained on stick-figure motion from written action programs (`edge/synth.py`), then
fine-tuned on PoseLift ([Real data](real-data.md)):

| Class | Variants |
|---|---|
| NORMAL | walk, browse (reach, inspect, put back), basket, **own phone to pocket**, touch face, hold garment up, **fold garment**, adjust own bag |
| CONCEALMENT | reach shelf -> pocket / waistband / inside jacket / own bag, then a push |
| DAMAGE | pull a garment apart fast and repeatedly; rip downwards |

The bold NORMAL variants are deliberate hard negatives (they look like hiding / tearing). Each sample has a random
body size, view angle, limb lengths, speed, keypoint noise, missing joints and mirroring.

!!! note "Now fine-tuned on real footage"
    The synthetic model alone failed on real CCTV (65% false alarm rate on PoseLift). The shipped
    `models/stgcn.pt` / `stgcn.npz` (used for real cameras) is that model fine-tuned on **PoseLift** (real store
    CCTV, pose only) plus a
    small synthetic replay: 69.6% balanced accuracy, 5.5% false alarm rate, compared with the pretrained
    STG-NF (ICCV 2023) in [Real data](real-data.md). Your own labelled clips still help most:
    `python -m edge.extract` then `python -m edge.train --data data/processed/keypoints.npz`.

## Classical vs deep (course requirement)

`python -m edge.train` trains and compares, on the same windows:

1. **Classical rules**: hand-written geometry (hand far from the hips, then near a pocket / waist / chest for
   5+ frames; both hands in front with fast back-and-forth separation), 2 thresholds fitted on validation.
2. **Random forest** on 40 hand-crafted motion features (distances, speeds, elbow angles, separation changes).
3. **LSTM** (2 x 96) on the raw normalised keypoints.
4. **ST-GCN**.

Results: [Evaluation](reference/evaluation.md). The v1 video-level comparison (MOG2 + Canny + HOG vs
YOLOv8 + ByteTrack vs pose + LSTM, Step 9) is kept in `cv/` and reported there too.

## Running it

```bash
python -m edge.train                                   # ~10 min CPU: models/stgcn_sim.pt (synthetic) + comparison table
python -m edge.train_real                              # real CCTV: models/stgcn.pt + .npz for real cameras
python -m edge.worker --sim                            # 5 simulated cameras -> API_URL
python -m edge.worker --camera CAM-1-APPAREL --source rtsp://user:pass@192.168.1.20/stream1
python -m edge.worker --camera CAM-1-APPAREL --source clip.mp4 --loop
```

Environment: `API_URL`, `EDGE_SECRET` (same as the server), `EDGE_NODE`. The worker reconnects to a camera
that drops, retries webhooks with back-off, and applies Store Config changes from its 5 s heartbeat.
