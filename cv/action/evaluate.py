"""Step 5c: clip-level results for the trained action models, in exactly the
format of cv/classical and cv/deep, so cv.compare puts them in the same table.

    python -m cv.action.evaluate --model runs/action/lstm.pt --out results/action_lstm
    python -m cv.action.evaluate --model runs/action/rf.pkl  --out results/action_rf
    python -m cv.compare results/classical results/deep results/action_rf results/action_lstm

A clip is called conceal if any person in it has a window with P(conceal) at
or above the fitted threshold (after averaging 3 neighbouring windows), else
pick if any window reaches the pick threshold, else normal. per_clip.csv also
says which temporary customer id and what time triggered it (for Step 7 text).
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from cv.classical.rules import metrics
from .config import LABELS, ActionConfig
from .dataset import clip_scores, clip_timeline, decide, load_cache, split_windows
from .models import load_model

STAGES = ["decode", "detect", "track", "logic", "pose", "classify"]
NAMES = {"lstm": "YOLOv8 + ByteTrack + MediaPipe + LSTM",
         "rf": "YOLOv8 + ByteTrack + MediaPipe + random forest"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="runs/action/lstm.pt")
    ap.add_argument("--cache", default=None, help="default: the cache the model was trained on")
    ap.add_argument("--out", default=None, help="default: results/action_<model name>")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=42, help="same seed as train.py (val hold-out)")
    a = ap.parse_args()

    model, blob = load_model(a.model, a.device)
    cfg = ActionConfig(**blob["cfg"])
    rules = blob["clip_rules"]
    cache = a.cache or blob.get("cache", "data/processed/keypoints")
    out = Path(a.out or f"results/action_{Path(a.model).stem}")
    out.mkdir(parents=True, exist_ok=True)
    clips = load_cache(cache, cfg, seed=a.seed)
    if not clips:
        raise SystemExit(f"no .npz files in {cache}")

    for c in clips:
        t0 = time.perf_counter()
        tl = clip_timeline(c, model, cfg)
        ms = 1000 * (time.perf_counter() - t0)
        c["scores"] = clip_scores(tl)
        c["pred"] = decide(c["scores"], rules)
        c["timing"] = {**{s: c["meta"]["timing"].get(s, 0.0) for s in STAGES[:-1]},
                       "classify": ms / max(c["meta"]["frames"], 1)}

    report = {"pipeline": NAMES[blob["kind"]] + ("" if cfg.use_context else " (keypoints only)"),
              "config": cfg.to_dict(), "rules_used": rules, "fitted": True, "weights": str(a.model),
              "detector_weights": clips[0]["meta"].get("weights"), "pose_model": cfg.pose_model,
              "machine": clips[0]["meta"].get("machine", "unknown"),
              "run_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    for split in ("train", "val", "test", "all"):
        sel = clips if split == "all" else [c for c in clips if c["split"] == split]
        if sel:
            report[split] = metrics([c["label"] for c in sel], [c["pred"] for c in sel])
    Xte, yte = split_windows(clips, "test", cfg)
    if len(yte):
        report["test_windows"] = metrics([LABELS[i] for i in yte],
                                         [LABELS[i] for i in model.predict_proba(Xte).argmax(1)])
    frames = np.array([max(c["meta"]["frames"], 1) for c in clips], dtype=float)
    ms = {s: float(np.average([c["timing"][s] for c in clips], weights=frames)) for s in STAGES}
    report["speed"] = {"fps_mean": 1000.0 / max(sum(ms.values()), 1e-6), "ms_per_frame": ms,
                       "note": "FPS from the sum of stage times; pose runs at pose_fps, so its ms is averaged over all frames"}
    report["tracking"] = {"person_ids_per_clip": float(np.mean([len(c["seqs"]) for c in clips]))}

    fields = ["sample", "label", "split", "pred", "p_conceal", "conceal_customer", "conceal_t",
              "p_pick", "pick_customer", "pick_t", "people", "frames"]
    with open(out / "per_clip.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for c in clips:
            row = {"sample": c["name"], "label": c["label"], "split": c["split"], "pred": c["pred"],
                   "people": len(c["seqs"]), "frames": c["meta"]["frames"]}
            for lab in ("conceal", "pick"):
                v, tid, step = c["scores"][lab]
                row[f"p_{lab}"] = round(v, 4)
                row[f"{lab}_customer"] = "" if tid is None else tid
                row[f"{lab}_t"] = "" if step is None else round(step / cfg.pose_fps, 2)
            w.writerow(row)
    with open(out / "metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    (out / "metrics.md").write_text(to_markdown(report))
    print((out / "metrics.md").read_text())


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def to_markdown(r):
    key = "test" if "test" in r else "all"
    m = r[key]
    lines = [f"# Action recognition results: {r['pipeline']} ({key} split, {m['n_clips']} clips)", "",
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
    if "test_windows" in r:
        tw = r["test_windows"]
        lines += ["", f"Window level ({tw['n_clips']} test windows of {r['config']['window_s']} s): "
                  f"accuracy {_pct(tw['accuracy'])}, macro F1 {tw['macro_f1']:.3f}."]
    lines += ["", "## Time per frame (ms)", "", "| Stage | ms |", "|---|---|"]
    for s, v in r["speed"]["ms_per_frame"].items():
        lines.append(f"| {s} | {v:.2f} |")
    lines += ["", f"Model: `{r['weights']}`, detector `{r['detector_weights']}`, pose `{r['pose_model']}`. "
              f"Mean temporary person IDs per clip: {r['tracking']['person_ids_per_clip']:.1f}.",
              f"Clip thresholds (fitted on val): `{r['rules_used']}`", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
