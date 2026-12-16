"""Step 3: run the classical baseline over labelled clips and log metrics.

Usage (from the repo root):
    python -m cv.classical.evaluate --data data/clips --out results/classical
    python -m cv.classical.evaluate --labels data/labels.csv --fit --vis 5

Clips come from one of
  * the Step 2 manifest, data/processed/manifest.csv (used by default when it
    exists): sample_id,source,file,label,start_frame,end_frame,fps,group,split
  * a folder with one sub-folder per label: data/clips/{normal,pick,conceal}/*.mp4
  * a CSV with columns clip,label[,split] (split = train or test)
"""
import argparse
import csv
import json
import platform
import random
import time
from pathlib import Path

import cv2
import numpy as np

from .config import Config
from .features import pocket_after_reach, process_clip
from .rules import LABELS, classify, fit, metrics

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".mpg", ".webm"}


def load_items(args):
    items = []
    manifest = Path(args.manifest) if args.manifest else None
    if manifest is None and not args.labels and Path("data/processed/manifest.csv").exists():
        manifest = Path("data/processed/manifest.csv")
    if manifest:
        with open(manifest, newline="") as f:
            for row in csv.DictReader(f):
                end = row.get("end_frame") or ""
                items.append({"clip": Path(row["file"]), "label": row["label"].strip().lower(),
                              "split": (row.get("split") or "").strip().lower(),
                              "start": int(row.get("start_frame") or 0),
                              "end": int(end) if end.strip() else None,
                              "name": row.get("sample_id") or row["file"]})
        print(f"reading {manifest}")
    elif args.labels:
        base = Path(args.labels).parent
        with open(args.labels, newline="") as f:
            for row in csv.DictReader(f):
                p = Path(row["clip"])
                items.append({"clip": p if p.is_absolute() else base / p,
                              "label": row["label"].strip().lower(),
                              "split": (row.get("split") or "").strip().lower()})
    else:
        for label in LABELS:
            for p in sorted(Path(args.data, label).glob("*")):
                if p.suffix.lower() in VIDEO_EXT:
                    items.append({"clip": p, "label": label, "split": ""})
    for i in items:
        i.setdefault("start", 0)
        i.setdefault("end", None)
        i.setdefault("name", str(i["clip"]))
    bad = {i["label"] for i in items} - set(LABELS)
    if bad:
        raise SystemExit(f"unknown labels {bad}; expected {LABELS}")
    # stratified 70/30 split for clips with no split given (fixed seed, repeatable)
    rng = random.Random(args.seed)
    for label in LABELS:
        todo = [i for i in items if i["label"] == label and not i["split"]]
        rng.shuffle(todo)
        n_test = max(1, round(len(todo) * args.test_frac)) if len(todo) > 1 else 0
        for k, i in enumerate(todo):
            i["split"] = "test" if k < n_test else "train"
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/clips")
    ap.add_argument("--manifest", help="Step 2 manifest.csv (default: data/processed/manifest.csv if present)")
    ap.add_argument("--labels", help="CSV with clip,label[,split]")
    ap.add_argument("--out", default="results/classical")
    ap.add_argument("--fit", action="store_true", help="tune rule thresholds on the train split")
    ap.add_argument("--vis", type=int, default=0, help="save overlay videos for the first N test clips")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = Config()
    items = load_items(args)
    if not items:
        raise SystemExit("no clips found")
    out = Path(args.out)
    (out / "vis").mkdir(parents=True, exist_ok=True)
    print(f"{len(items)} clips: " + ", ".join(
        f"{l}={sum(i['label'] == l for i in items)}" for l in LABELS))

    vis_left = args.vis
    for i in items:
        vis = None
        if vis_left and i["split"] == "test":
            safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in i["name"])
            vis, vis_left = out / "vis" / f"{safe}.mp4", vis_left - 1
        i["feats"], i["timing"], i["series"] = process_clip(
            i["clip"], cfg, vis, args.max_frames, i["start"], i["end"])
        print(f"  {i['label']:8s} {i['name'][:30]:30s} "
              f"{i['timing']['fps']:6.1f} fps  reach={i['feats']['reach_p95']:.3f} "
              f"pocket_after={i['feats']['pocket_after_reach']:.3f}")

    rules = cfg.rules
    train = [i for i in items if i["split"] == "train"]
    if args.fit and train:
        rules = fit([(i["feats"], i["series"], i["label"]) for i in train], rules, cfg.conceal_window_s)
        print("fitted rules:", rules)

    for i in items:
        i["pred"] = classify(i["feats"], i["series"], rules, cfg.conceal_window_s)
        # recompute with the thresholds actually used, so per_clip.csv matches the rules
        s = i["series"]
        i["feats"]["pocket_after_reach"] = pocket_after_reach(
            s["reach"], s["pocket"], s["fps"], rules["reach_thresh"], cfg.conceal_window_s)
        i["feats"]["reach_seconds"] = float((s["reach"] > rules["reach_thresh"]).sum() / s["fps"])

    report = {"config": cfg.to_dict(), "rules_used": rules, "fitted": bool(args.fit and train),
              "opencv": cv2.__version__, "machine": platform.processor() or platform.machine(),
              "run_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    for split in ("train", "val", "test", "all"):
        sel = items if split == "all" else [i for i in items if i["split"] == split]
        if sel:
            report[split] = metrics([i["label"] for i in sel], [i["pred"] for i in sel])
    stages = ["preprocess", "bgsub", "edges", "hog", "zones"]
    frames = np.array([i["feats"]["frames"] for i in items], dtype=float)
    report["speed"] = {
        "fps_mean": float(np.average([i["timing"]["fps"] for i in items], weights=frames)),
        "ms_per_frame": {s: float(np.average([i["timing"][s] for i in items], weights=frames))
                         for s in stages},
    }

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
    lines = [f"# Classical baseline results ({key} split, {m['n_clips']} clips)", "",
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
    lines += ["", f"Rules used ({'fitted on train' if r['fitted'] else 'hand-set'}): `{r['rules_used']}`", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
