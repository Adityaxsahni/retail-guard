"""Step 4: run YOLOv8 + ByteTrack + pick/conceal rules over labelled clips and
log metrics in the same format as the classical baseline (cv/classical), so
the two rows line up in the Step 9 comparison table.

Usage (from the repo root):
    # stock COCO model, no fine-tuning (zero-shot row for the report)
    python -m cv.deep.evaluate --out results/deep_coco --fit --vis 5
    # your fine-tuned detector
    python -m cv.deep.evaluate --weights runs/detect/drishticart/weights/best.pt \
        --out results/deep --fit --vis 5

Clips are read exactly like cv/classical/evaluate.py: data/processed/manifest.csv
by default, or --data folder with {normal,pick,conceal}/ sub-folders, or --labels CSV.
"""
import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np

from cv.classical.evaluate import load_items
from .config import DeepConfig
from .detector import Detector
from .pipeline import process_clip
from .rules import LABELS, classify, fit, metrics

STAGES = ["decode", "detect", "track", "logic"]


def device_name(det):
    try:
        import torch
        dev = next(det.model.model.parameters()).device
        if dev.type == "cuda":
            return torch.cuda.get_device_name(dev)
    except Exception:
        pass
    return f"CPU ({platform.processor() or platform.machine()})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/clips")
    ap.add_argument("--manifest", help="Step 2 manifest.csv (default: data/processed/manifest.csv if present)")
    ap.add_argument("--labels", help="CSV with clip,label[,split]")
    ap.add_argument("--weights", default=None, help="YOLO weights (default yolov8n.pt, COCO)")
    ap.add_argument("--device", default=None, help="0 for the first GPU, or cpu")
    ap.add_argument("--half", action="store_true", help="FP16 inference (GPU only)")
    ap.add_argument("--out", default="results/deep")
    ap.add_argument("--fit", action="store_true", help="tune rule thresholds on the train split")
    ap.add_argument("--vis", type=int, default=0, help="save overlay videos for the first N test clips")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = DeepConfig()
    if args.weights:
        cfg.weights = args.weights
    if args.device is not None:
        cfg.device = args.device
    cfg.half = args.half
    items = load_items(args)
    if not items:
        raise SystemExit("no clips found")
    out = Path(args.out)
    (out / "vis").mkdir(parents=True, exist_ok=True)
    print(f"{len(items)} clips: " + ", ".join(f"{l}={sum(i['label'] == l for i in items)}" for l in LABELS))

    det = Detector(cfg)
    vis_left = args.vis
    for i in items:
        vis = None
        if vis_left and i["split"] == "test":
            safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in i["name"])
            vis, vis_left = out / "vis" / f"{safe}.mp4", vis_left - 1
        i["feats"], i["timing"], i["series"], _, _ = process_clip(
            i["clip"], cfg, det, vis, args.max_frames, i["start"], i["end"])
        print(f"  {i['label']:8s} {i['name'][:30]:30s} {i['timing']['fps']:6.1f} fps  "
              f"ids={int(i['feats']['n_person_ids'])} held={i['feats']['max_held_s']:.2f}s "
              f"vanish={int(i['feats']['n_vanish'])}")

    rules = dict(cfg.rules)
    train = [i for i in items if i["split"] == "train"]
    if args.fit and train:
        rules = fit([(i["feats"], i["series"], i["label"]) for i in train], rules)
        print("fitted rules:", rules)
    for i in items:
        i["pred"] = classify(i["feats"], i["series"], rules)

    import cv2
    import ultralytics
    report = {"pipeline": "YOLOv8 + ByteTrack + rules", "config": cfg.to_dict(), "rules_used": rules,
              "fitted": bool(args.fit and train), "weights": cfg.weights,
              "ultralytics": ultralytics.__version__, "opencv": cv2.__version__,
              "machine": device_name(det), "run_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    for split in ("train", "val", "test", "all"):
        sel = items if split == "all" else [i for i in items if i["split"] == split]
        if sel:
            report[split] = metrics([i["label"] for i in sel], [i["pred"] for i in sel])
    frames = np.array([max(i["feats"]["frames"], 1) for i in items], dtype=float)
    report["speed"] = {
        "fps_mean": float(np.average([i["timing"]["fps"] for i in items], weights=frames)),
        "ms_per_frame": {s: float(np.average([i["timing"][s] for i in items], weights=frames)) for s in STAGES},
    }
    report["tracking"] = {"person_ids_per_clip": float(np.mean([i["feats"]["n_person_ids"] for i in items]))}

    fields = ["sample", "clip", "label", "split", "pred", "fps"] + list(items[0]["feats"])
    with open(out / "per_clip.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i in items:
            w.writerow({"sample": i["name"], "clip": str(i["clip"]), "label": i["label"], "split": i["split"],
                        "pred": i["pred"], "fps": round(i["timing"]["fps"], 2),
                        **{k: round(v, 5) for k, v in i["feats"].items()}})
    with open(out / "metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    (out / "metrics.md").write_text(to_markdown(report))
    print((out / "metrics.md").read_text())


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def to_markdown(r):
    key = "test" if "test" in r else "all"
    m = r[key]
    lines = [f"# Deep pipeline results: YOLOv8 + ByteTrack + rules ({key} split, {m['n_clips']} clips)", "",
             "| Metric | Value |", "|---|---|",
             f"| Accuracy (3-class) | {_pct(m['accuracy'])} |",
             f"| Macro F1 | {m['macro_f1']:.3f} |",
             f"| False alarm rate (normal flagged) | {_pct(m['false_alarm_rate'])} |",
             f"| False staff alerts (non-theft called conceal) | {_pct(m['false_alert_rate_conceal'])} |",
             f"| Conceal recall | {_pct(m['per_class']['conceal']['recall'])} |",
             f"| Speed | {r['speed']['fps_mean']:.1f} FPS on {r['machine']} |", "",
             "## Per class", "", "| Class | Precision | Recall | F1 | Clips |", "|---|---|---|---|---|"]
    for c in LABELS:
        p = m["per_class"][c]
        lines.append(f"| {c} | {_pct(p['precision'])} | {_pct(p['recall'])} | {p['f1']:.3f} | {p['support']} |")
    lines += ["", "## Confusion matrix (rows = true, columns = predicted)", "",
              "| | " + " | ".join(LABELS) + " |", "|---" * (len(LABELS) + 1) + "|"]
    for t in LABELS:
        lines.append(f"| **{t}** | " + " | ".join(str(m["confusion"][t][p]) for p in LABELS) + " |")
    lines += ["", "## Time per frame (ms)", "", "| Stage | ms |", "|---|---|"]
    for s, v in r["speed"]["ms_per_frame"].items():
        lines.append(f"| {s} | {v:.2f} |")
    lines += ["", f"Weights: `{r['weights']}` (Ultralytics {r['ultralytics']}). "
              f"Mean temporary person IDs per clip: {r['tracking']['person_ids_per_clip']:.1f}.",
              f"Rules used ({'fitted on train' if r['fitted'] else 'hand-set'}): `{r['rules_used']}`", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
