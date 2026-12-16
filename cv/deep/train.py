"""Step 4: fine-tune YOLOv8 and record detection metrics.

    # on Colab (GPU), from the repo root
    python -m cv.deep.train --data data/processed/det/data.yaml --name drishticart --epochs 50
    # keep runs on Google Drive so a disconnect does not lose them
    python -m cv.deep.train --data data/processed/det/data.yaml --name drishticart \
        --project /content/drive/MyDrive/drishticart/runs
    # continue after a disconnect
    python -m cv.deep.train --resume /content/drive/MyDrive/drishticart/runs/drishticart/weights/last.pt
    # only measure an existing model
    python -m cv.deep.train --val-only runs/detect/drishticart/weights/best.pt --data data/processed/det/data.yaml

Writes results/deep_detect/<name>/detect_metrics.md and .json: precision,
recall, mAP@0.5 and mAP@0.5:0.95 per class, and ms per image.
"""
import argparse
import json
import platform
import time
from pathlib import Path


def gpu_name():
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return f"CPU ({platform.processor() or platform.machine()})"


def validate(weights, data, imgsz, batch, name, device=None):
    from ultralytics import YOLO
    model = YOLO(weights)
    m = model.val(data=data, imgsz=imgsz, batch=batch, split="val", plots=False, verbose=False,
                  max_det=1000, device=device)
    box = m.box
    per = {}
    for j, c in enumerate(m.ap_class_index):
        p, r, ap50, ap = box.class_result(j)
        per[m.names[int(c)]] = {"precision": float(p), "recall": float(r), "map50": float(ap50), "map50_95": float(ap)}
    rep = {"weights": str(weights), "data": str(data), "imgsz": imgsz, "machine": gpu_name(),
           "map50": float(box.map50), "map50_95": float(box.map), "precision": float(box.mp),
           "recall": float(box.mr), "per_class": per, "speed_ms": {k: float(v) for k, v in m.speed.items()},
           "run_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    out = Path("results/deep_detect") / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "detect_metrics.json").write_text(json.dumps(rep, indent=2))
    lines = [f"# Detector results: {Path(weights).name} ({name})", "",
             "| Metric | Value |", "|---|---|",
             f"| mAP@0.5 | {rep['map50']:.3f} |", f"| mAP@0.5:0.95 | {rep['map50_95']:.3f} |",
             f"| Precision | {rep['precision']:.3f} |", f"| Recall | {rep['recall']:.3f} |",
             f"| Image size | {imgsz} |", f"| Hardware | {rep['machine']} |", "",
             "## Per class", "", "| Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |", "|---|---|---|---|---|"]
    for c, v in per.items():
        lines.append(f"| {c} | {v['precision']:.3f} | {v['recall']:.3f} | {v['map50']:.3f} | {v['map50_95']:.3f} |")
    lines += ["", "## Time per image (ms)", "", "| Stage | ms |", "|---|---|"]
    lines += [f"| {k} | {v:.2f} |" for k, v in rep["speed_ms"].items()]
    lines += ["", "Validation labels that came from a teacher model (pseudo-labels) make these numbers "
              "optimistic. Report mAP on a hand-checked set if you have one.", ""]
    (out / "detect_metrics.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed/det/data.yaml")
    ap.add_argument("--model", default="yolov8n.pt", help="start from COCO weights (n = fastest, s = better)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=-1, help="-1 = pick the largest that fits the GPU")
    ap.add_argument("--patience", type=int, default=15, help="stop early after N epochs without improvement")
    ap.add_argument("--project", default="runs/detect")
    ap.add_argument("--name", default="drishticart")
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=2, help="Colab has 2 CPU cores")
    ap.add_argument("--resume", default=None, help="last.pt of an interrupted run")
    ap.add_argument("--val-only", default=None, help="weights to validate, no training")
    a = ap.parse_args()

    from ultralytics import YOLO
    if a.val_only:
        validate(a.val_only, a.data, a.imgsz, 16 if a.batch < 1 else a.batch, a.name, a.device)
        return
    if a.resume:
        model = YOLO(a.resume)
        model.train(resume=True)
    else:
        model = YOLO(a.model)
        model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, patience=a.patience,
                    project=str(Path(a.project).resolve()), name=a.name, exist_ok=True, device=a.device,
                    workers=a.workers, seed=0, deterministic=False, plots=True,
                    close_mosaic=10,  # last 10 epochs without mosaic, closer to real frames
                    max_det=1000)     # SKU-110K shelves have up to ~700 products per image
    best = Path(model.trainer.best)
    print("best weights:", best)
    validate(best, a.data, a.imgsz, 16 if a.batch < 1 else a.batch, a.name, a.device)


if __name__ == "__main__":
    main()
