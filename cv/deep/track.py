"""Step 4: run YOLOv8 + ByteTrack on one video and see what it finds.

    python -m cv.deep.track --video data/own_clips/hide_bag_cam1_top_20261212_004.mp4
    python -m cv.deep.track --video clip.mp4 --weights runs/detect/drishticart/weights/best.pt
    python -m cv.deep.track --video 0          # webcam (nothing is saved unless --out)

Writes to --out (default results/deep_track/<video name>/):
  tracks.csv   frame, kind (person/product), temporary track id, box, confidence
  events.csv   pick / putback / conceal events with the customer's temporary id,
               time and the product's camera label (Step 6 reads this file)
  carts.json   temporary virtual cart per customer id (Step 6 will store these)
  overlay.mp4  boxes, ids and events, with heads blurred

Temporary IDs restart at 1 for every video. No face, crop or appearance
feature is stored.
"""
import argparse
import csv
import json
from pathlib import Path

from .config import DeepConfig
from .detector import Detector
from .pipeline import process_clip


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="video file, or a webcam index like 0")
    ap.add_argument("--weights", default=None, help="YOLO weights (default: config, yolov8n.pt)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--no-video", action="store_true", help="skip overlay.mp4")
    ap.add_argument("--device", default=None, help="e.g. 0 for the first GPU, or cpu")
    a = ap.parse_args()

    cfg = DeepConfig()
    if a.weights:
        cfg.weights = a.weights
    if a.device is not None:
        cfg.device = a.device
    src = int(a.video) if a.video.isdigit() else a.video
    out = Path(a.out or f"results/deep_track/{Path(str(a.video)).stem}")
    out.mkdir(parents=True, exist_ok=True)

    det = Detector(cfg)
    feats, timing, series, it, rows = process_clip(
        src, cfg, det, None if a.no_video else out / "overlay.mp4", a.max_frames)

    with open(out / "tracks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "kind", "track_id", "x1", "y1", "x2", "y2", "conf"])
        w.writerows(rows)
    with open(out / "events.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "t", "source", "type", "person", "product", "label", "held_s"])
        w.writeheader()
        w.writerows([{**e, "source": "step4", "label": det.product_label.get(e["product"], "product")}
                     for e in it.events])
    (out / "carts.json").write_text(json.dumps({f"customer_{k}": v for k, v in it.cart.items()}, indent=2))

    print(f"{int(feats['frames'])} frames at {timing['fps']:.1f} FPS "
          f"(decode {timing['decode']:.1f} ms, detect {timing['detect']:.1f} ms, "
          f"track {timing['track']:.2f} ms, logic {timing['logic']:.2f} ms per frame)")
    print(f"{int(feats['n_person_ids'])} customer ids, {int(feats['n_product_ids'])} product tracks, "
          f"{len(it.events)} events")
    for e in it.events:
        print(f"  t={e['t']:6.2f}s  {e['type']:8s} customer {e['person']}  (product track {e['product']}, "
              f"held {e['held_s']} s)")
    print("wrote", out)


if __name__ == "__main__":
    main()
