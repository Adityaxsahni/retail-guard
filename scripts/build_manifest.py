"""Step 2: merge every video source into one table for training (Steps 3 and 5).

Writes data/processed/manifest.csv with one row per labelled video segment:
    sample_id, source, file, label, start_frame, end_frame, fps, group, split

- Own clips: one row per segment from data/labels/own_clips.csv.
- Public video datasets: one row per video, label from configs/datasets.yaml label_map.
  For DCSASS (UCF-Crime repack) the per-clip 0/1 labels in its Labels/*.csv are used
  when found, because many sub-clips of a shoplifting video show no theft.
- `group` keeps pieces of the same original video together, so the train/val/test
  split never leaks one recording into two splits.
- Image-only datasets (SKU-110K) are for detection (Step 4) and are not listed here.

Usage:
    python scripts/build_manifest.py
    python scripts/build_manifest.py --val 0.15 --test 0.15 --seed 42
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from common import LABELS, MANIFEST_CSV, ROOT, VIDEO_EXT, load_config, map_label, rel
from label_clips import read_rows

COLUMNS = ["sample_id", "source", "file", "label", "start_frame", "end_frame", "fps", "group", "split"]


def probe(path: Path) -> tuple[float, int]:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return fps, n


def dcsass_labels(root: Path) -> dict[str, str]:
    """GUESS at DCSASS layout: Labels/<Class>.csv rows like  Shoplifting001_x264_0,Shoplifting,1 .
    Returns {clip stem: our label}. Empty if the files are not found."""
    out = {}
    for csv_path in root.rglob("*.csv"):
        if "label" not in str(csv_path.parent).lower():
            continue
        with open(csv_path, newline="", encoding="utf-8", errors="ignore") as f:
            for row in csv.reader(f):
                if len(row) >= 2 and row[-1].strip() in ("0", "1"):
                    out[row[0].strip()] = "conceal" if row[-1].strip() == "1" else "normal"
    return out


def public_rows(name: str, cfg: dict) -> list[dict]:
    root = ROOT / cfg["dest"]
    if not root.exists() or "label_map" not in cfg:
        return []
    per_clip = dcsass_labels(root) if "dcsass" in cfg.get("slug", "") else {}
    rows = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in VIDEO_EXT or not p.is_file():
            continue
        # Match keywords on the path inside the dataset folder only, so the
        # folder name "shoplifting_kaggle" itself does not count.
        label = per_clip.get(p.stem) or map_label(p.relative_to(root).as_posix(), cfg["label_map"])
        if label is None:
            continue
        fps, n = probe(p)
        if n <= 0:
            continue
        # DCSASS sub-clips sit in a folder named after the source video.
        group = p.parent.name if p.stem in per_clip else p.stem
        rows.append({"sample_id": f"{name}:{p.stem}", "source": name, "file": rel(p), "label": label,
                     "start_frame": 0, "end_frame": n - 1, "fps": round(fps, 3),
                     "group": f"{name}:{group}"})
    return rows


def own_rows() -> list[dict]:
    rows = []
    for r in read_rows():
        rows.append({"sample_id": f"own:{r['clip_id']}:{r['start_frame']}", "source": "own",
                     "file": r["file"], "label": r["label"], "start_frame": r["start_frame"],
                     "end_frame": r["end_frame"], "fps": r["fps"], "group": f"own:{r['clip_id']}"})
    return rows


def assign_split(group: str, val: float, test: float, seed: int) -> str:
    h = int(hashlib.md5(f"{seed}:{group}".encode()).hexdigest(), 16) % 10_000 / 10_000
    return "test" if h < test else "val" if h < test + val else "train"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = own_rows()
    for name, cfg in load_config()["datasets"].items():
        found = public_rows(name, cfg)
        if found:
            print(f"{name}: {len(found)} videos")
        rows += found
    rows = [r for r in rows if r["label"] in LABELS]
    for r in rows:
        r["split"] = assign_split(r["group"], args.val, args.test, args.seed)

    MANIFEST_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)

    table = defaultdict(Counter)
    for r in rows:
        table[r["split"]][r["label"]] += 1
    print(f"\nwrote {len(rows)} rows to {rel(MANIFEST_CSV)}")
    print(f"{'split':<6}" + "".join(f"{lb:>9}" for lb in LABELS))
    for sp in ("train", "val", "test"):
        print(f"{sp:<6}" + "".join(f"{table[sp][lb]:>9}" for lb in LABELS))
    if not any(r["label"] == "pick" for r in rows):
        print("\nNote: no 'pick' samples yet. Only your own clips provide them.")


if __name__ == "__main__":
    main()
