"""Keypoint windows from YOUR labelled clips, to train ST-GCN on real data.

    python -m edge.extract                      # data/labels/own_clips.csv (Step 2 labels)
    python -m edge.extract --manifest data/processed/manifest.csv
    python -m edge.train --data data/processed/keypoints.npz

Label mapping: normal, pick, putback -> NORMAL; conceal -> CONCEALMENT;
damage / tear -> DAMAGE (add `damage` clips with scripts/label_clips.py; record
them with an old cloth, never store stock). Per clip, the person with the
longest track (the actor) is used; windows of 30 frames at 15 fps, hop 0.5 s.
Splits follow the manifest's `split` column (one recording stays in one split),
otherwise 70/15/15 by clip. Only keypoints are saved: no images, no faces.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .pose import YoloPose
from .skeleton import CLASSES

ROOT = Path(__file__).resolve().parents[1]
MAP = {"normal": 0, "pick": 0, "putback": 0, "conceal": 1, "damage": 2, "tear": 2}


def clip_keypoints(pose, path, start=0, end=None, fps_out=15):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, round(fps / fps_out))
    tracks = defaultdict(list)
    i = 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    while True:
        ok, f = cap.read()
        if not ok or (end and start + i > end):
            break
        if i % step == 0:
            for p in pose(f):
                if p.track_id >= 0:
                    tracks[p.track_id].append((i // step, p.kpts))
        i += 1
    cap.release()
    if not tracks:
        return None
    tid = max(tracks, key=lambda t: len(tracks[t]))
    n = max(k for k, _ in tracks[tid]) + 1
    seq = np.zeros((n, 17, 3), np.float32)
    for k, kp in tracks[tid]:
        seq[k] = kp
    return seq


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default=str(ROOT / "data" / "labels" / "own_clips.csv"))
    ap.add_argument("--manifest", help="use data/processed/manifest.csv (has splits) instead")
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "keypoints.npz"))
    ap.add_argument("--weights", default="yolov8n-pose.pt")
    ap.add_argument("--T", type=int, default=30)
    a = ap.parse_args(argv)
    rows = list(csv.DictReader(open(a.manifest or a.labels, encoding="utf-8")))
    rng = np.random.default_rng(0)
    X, y, split = [], [], []
    for r in rows:
        lab = MAP.get(r["label"].strip().lower())
        if lab is None:
            continue
        path = Path(r["file"]) if Path(r["file"]).is_absolute() else ROOT / r["file"]
        pose = YoloPose(a.weights)                     # fresh tracker per clip
        seq = clip_keypoints(pose, path, int(r.get("start_frame") or 0),
                             int(r["end_frame"]) if r.get("end_frame") else None)
        if seq is None or len(seq) < a.T:
            print("skip (too short / nobody found):", path)
            continue
        sp = r.get("split") or rng.choice(["train", "val", "test"], p=[0.7, 0.15, 0.15])
        for s in range(0, len(seq) - a.T + 1, 7):
            X.append(seq[s:s + a.T]); y.append(lab); split.append(sp)
        print(f"{path.name}: {r['label']} -> {CLASSES[lab]}, {len(seq)} frames")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, X=np.stack(X), y=np.array(y), split=np.array(split))
    print(f"{len(y)} windows -> {a.out}")


if __name__ == "__main__":
    main()
