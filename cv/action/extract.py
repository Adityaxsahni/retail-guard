"""Step 5a: labelled clips -> body keypoints per tracked person, saved to disk.

This is the slow part (YOLOv8 + ByteTrack + MediaPipe on every clip), so it
runs once and writes one small .npz per clip. Training and evaluation then
read only those files and take seconds.

Usage (from the repo root):
    python -m cv.action.extract                         # data/processed/manifest.csv
    python -m cv.action.extract --weights runs/detect/drishticart/weights/best.pt --device 0
    python -m cv.action.extract --data data/clips       # or {normal,pick,conceal}/ folders

Clips and splits are read exactly like cv/classical and cv/deep. Already
extracted clips are skipped (safe to re-run after a Colab disconnect);
--overwrite redoes them.

Each .npz holds, per tracked person and pose step: temporary track id, 22 body
keypoints (no face points), person box, nearest bag box and a "holding a
product" flag. No image, crop or face point is saved.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from cv.classical.evaluate import load_items
from cv.deep.config import DeepConfig
from cv.deep.detector import Detector
from cv.deep.evaluate import device_name
from .config import ActionConfig
from .pose import PoseEstimator
from .stream import PoseStream, rows_to_arrays


def safe_name(name):
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(name))[-120:]


def extract_clip(item, stream: PoseStream, max_frames=None):
    cap = cv2.VideoCapture(str(item["clip"]))
    if not cap.isOpened():
        raise IOError(f"cannot open {item['clip']}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps > 120 or fps < 1:
        fps = 25.0
    if item["start"]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, item["start"])
    seg_len = None if item["end"] is None else item["end"] - item["start"] + 1
    stream.reset(fps)
    rows, n, dec = [], 0, 0.0
    t0 = time.perf_counter()
    while not ((max_frames and n >= max_frames) or (seg_len and n >= seg_len)):
        a = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            break
        dec += 1000 * (time.perf_counter() - a)
        _, r = stream.step(frame)
        rows += r
        n += 1
    total = time.perf_counter() - t0
    cap.release()
    feats, _ = stream.it.finish()
    timing = {"decode": dec / max(n, 1), **stream.timing(), "fps": n / total if total > 0 else 0.0}
    return rows, fps, n, timing, feats, stream.it.events


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/clips")
    ap.add_argument("--manifest", help="Step 2 manifest.csv (default: data/processed/manifest.csv if present)")
    ap.add_argument("--labels", help="CSV with clip,label[,split]")
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--weights", default=None, help="YOLO weights from Step 4 (default yolov8n.pt, COCO)")
    ap.add_argument("--device", default=None, help="0 for the first GPU, or cpu")
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--pose-model", default=None, help="lite | full | heavy, or a .task file")
    ap.add_argument("--pose-fps", type=float, default=None)
    ap.add_argument("--out", default="data/processed/keypoints")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg, dcfg = ActionConfig(), DeepConfig()
    if args.pose_model:
        cfg.pose_model = args.pose_model
    if args.pose_fps:
        cfg.pose_fps = args.pose_fps
    if args.weights:
        dcfg.weights = args.weights
    if args.device is not None:
        dcfg.device = args.device
    dcfg.half = args.half
    items = load_items(args)
    if not items:
        raise SystemExit("no clips found")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    det = Detector(dcfg)
    machine = device_name(det)
    stream = PoseStream(cfg, dcfg, det, PoseEstimator(cfg))
    done = 0
    for i in items:
        f = out / f"{safe_name(i['name'])}.npz"
        if f.exists() and not args.overwrite:
            continue
        rows, fps, n, timing, feats, events = extract_clip(i, stream, args.max_frames)
        arrs = rows_to_arrays(rows)
        found = int(np.isfinite(arrs["kps"][:, 0, 0]).sum()) if len(rows) else 0
        meta = {"name": str(i["name"]), "clip": str(i["clip"]), "label": i["label"], "split": i["split"],
                "fps": fps, "frames": n, "pose_fps": cfg.pose_fps, "pose_model": cfg.pose_model,
                "weights": dcfg.weights, "machine": machine, "timing": timing, "step4_feats": feats, "step4_events": events,
                "person_steps": len(rows), "pose_found": found}
        np.savez_compressed(f, meta=json.dumps(meta), **arrs)
        done += 1
        print(f"  {i['label']:8s} {str(i['name'])[:34]:34s} {timing['fps']:6.1f} fps  "
              f"ids={len(set(arrs['tid'].tolist()))} pose found {found}/{len(rows)}")
    stream.pose.close()
    print(f"extracted {done} clips ({len(items) - done} already there) -> {out}")


if __name__ == "__main__":
    main()
