"""Step 4: build the YOLO training sets for the person + product (+ bag) detector.

Two stages, because no public dataset labels people AND products in store CCTV:

  1) product   SKU-110K subset, one class "product" (its boxes are hand-labelled).
               Train a product-only model on it first (cv.deep.train).
  2) final     Three classes: 0 person, 1 product, 2 bag.
               * SKU-110K subset: product boxes from its labels; person and bag
                 boxes added by a COCO "teacher" model (yolov8m.pt).
               * Frames from your CCTV videos (Step 2 manifest, train/val split
                 videos only, so the clip test set stays unseen): person and bag
                 boxes from the COCO teacher, product boxes from the stage-1
                 product model. These are PSEUDO-LABELS: check a sample by eye
                 (--preview) and fix them in CVAT/Label Studio if you can.
               * --extra: any folder you hand-labelled in YOLO format with the
                 same three classes (images/{train,val}, labels/{train,val}).

Usage (from the repo root, after `python scripts/download_datasets.py sku110k`):
    python -m cv.deep.prepare_data product --sku data/raw/SKU-110K --train 2000 --val 300
    python -m cv.deep.train --data data/processed/det_product/data.yaml --name product --epochs 30
    python -m cv.deep.prepare_data final --sku data/processed/det_product --train 2000 --val 300 \
        --teacher yolov8m.pt --product-teacher runs/detect/product/weights/best.pt --preview 20
    python -m cv.deep.train --data data/processed/det/data.yaml --name drishticart --epochs 50

GUESS: 2000 SKU images is enough for a free Colab T4 session (about 1 h for
30 epochs at 640 px with yolov8n). Use more if you have time.
"""
import argparse
import csv
import os
import random
import shutil
from pathlib import Path

import cv2

FINAL_NAMES = ["person", "product", "bag"]
COCO_PERSON, COCO_BAGS = {"person"}, {"backpack", "handbag", "suitcase"}


COPY = False  # set by --copy


def link_or_copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if COPY:
        shutil.copy2(src, dst)
        return
    try:
        os.symlink(Path(src).resolve(), dst)
    except OSError:  # Windows without symlink rights, or a filesystem that refuses links
        shutil.copy2(src, dst)


def sku_split(root, split):
    """Image paths of one SKU-110K split. Works with the Ultralytics layout
    (train.txt / val.txt list ./images/<name>.jpg; labels/<name>.txt) and with an
    already prepared product set (images/train, labels/train), e.g. det_product."""
    if (root / "images" / split).is_dir():
        return sorted(p for p in (root / "images" / split).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    lst = root / f"{split}.txt"
    if lst.exists():
        return [root / l.strip().lstrip("./") for l in lst.read_text().splitlines() if l.strip()]
    return sorted((root / "images").glob(f"{split}_*.jpg"))


def sku_labels(root, img):
    p = root / "labels" / img.parent.name / (img.stem + ".txt")
    if not p.exists():
        p = root / "labels" / (img.stem + ".txt")
    return [l.split() for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def yolo_line(cls, xyxyn):
    x1, y1, x2, y2 = (min(max(float(v), 0.0), 1.0) for v in xyxyn)
    return f"{cls} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"


def teacher_boxes(model, img, conf, wanted):
    """{our class id: [xyxyn, ...]} from a model, keeping only names in `wanted` (name -> our id)."""
    r = model.predict(img, conf=conf, verbose=False)[0]
    out = []
    for b, k in zip(r.boxes.xyxyn.cpu().numpy(), r.boxes.cls.cpu().numpy()):
        name = model.names[int(k)].lower()
        if name in wanted:
            out.append(yolo_line(wanted[name], b))
    return out


def write_yaml(out, names):
    lines = [f"path: {out.resolve().as_posix()}", "train: images/train", "val: images/val", "names:"]
    lines += [f"  {i}: {n}" for i, n in enumerate(names)]
    (out / "data.yaml").write_text("\n".join(lines) + "\n")


def manifest_videos(path, splits):
    """Unique video files from the Step 2 manifest with their split."""
    seen = {}
    if not Path(path).exists():
        return seen
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            s = (row.get("split") or "").strip().lower()
            if s in splits:
                seen.setdefault(row["file"], "train" if s == "train" else "val")
    return seen


def frames(video, every_s, max_n):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step, i, n = max(1, int(round(every_s * fps))), 0, 0
    while n < max_n:
        ok, fr = cap.read()
        if not ok:
            break
        if i % step == 0:
            yield i, fr
            n += 1
        i += 1
    cap.release()


def preview(out, n, names):
    """Draw labels on a few training images so you can check them by eye."""
    imgs = sorted((out / "images" / "train").glob("*"))
    random.Random(0).shuffle(imgs)
    pv = out / "preview"
    pv.mkdir(exist_ok=True)
    colors = [(0, 200, 0), (255, 0, 255), (0, 140, 255)]
    for img in imgs[:n]:
        im = cv2.imread(str(img))
        if im is None:
            continue
        h, w = im.shape[:2]
        lab = out / "labels" / "train" / (img.stem + ".txt")
        for l in (lab.read_text().splitlines() if lab.exists() else []):
            c, x, y, bw, bh = l.split()
            c, x, y, bw, bh = int(c), float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
            cv2.rectangle(im, (int(x - bw / 2), int(y - bh / 2)), (int(x + bw / 2), int(y + bh / 2)),
                          colors[c % 3], 2)
        cv2.imwrite(str(pv / (img.stem + ".jpg")), im)
    print(f"preview images (person green, product magenta, bag orange): {pv}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["product", "final"])
    ap.add_argument("--sku", default="data/raw/SKU-110K", help="Ultralytics SKU-110K folder")
    ap.add_argument("--train", type=int, default=2000, help="SKU-110K train images to use")
    ap.add_argument("--val", type=int, default=300, help="SKU-110K val images to use")
    ap.add_argument("--out", default=None, help="default data/processed/det_product or data/processed/det")
    ap.add_argument("--teacher", default="yolov8m.pt", help="COCO model that labels person and bag")
    ap.add_argument("--product-teacher", default=None, help="stage-1 product model, labels products in CCTV frames")
    ap.add_argument("--manifest", default="data/processed/manifest.csv")
    ap.add_argument("--every", type=float, default=1.0, help="seconds between extracted CCTV frames")
    ap.add_argument("--per-video", type=int, default=15, help="max frames per CCTV video")
    ap.add_argument("--teacher-conf", type=float, default=0.40)   # GUESS
    ap.add_argument("--product-conf", type=float, default=0.35)   # GUESS
    ap.add_argument("--extra", default=None, help="hand-labelled YOLO folder with the 3 final classes")
    ap.add_argument("--preview", type=int, default=0, help="draw labels on N train images")
    ap.add_argument("--copy", action="store_true",
                    help="copy images instead of linking them (use this before saving the set to Google Drive)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    global COPY
    COPY = a.copy

    sku = Path(a.sku)
    out = Path(a.out or ("data/processed/det_product" if a.stage == "product" else "data/processed/det"))
    if out.exists():
        shutil.rmtree(out)
    rng = random.Random(a.seed)
    counts = {"train": 0, "val": 0}

    teacher = product_teacher = None
    if a.stage == "final":
        from ultralytics import YOLO
        teacher = YOLO(a.teacher)
        product_teacher = YOLO(a.product_teacher) if a.product_teacher else None

    # ---- SKU-110K subset ----
    if sku.exists():
        for split, n in (("train", a.train), ("val", a.val)):
            imgs = [p for p in sku_split(sku, split) if p.exists()]
            rng.shuffle(imgs)
            for img in imgs[:n]:
                name = img.name if img.name.startswith("sku_") else f"sku_{img.name}"
                dst = out / "images" / split / name
                link_or_copy(img, dst)
                cls = 0 if a.stage == "product" else 1
                lines = [" ".join([str(cls)] + l[1:5]) for l in sku_labels(sku, img)]
                if a.stage == "final":
                    lines += teacher_boxes(teacher, str(img), a.teacher_conf,
                                           {**{k: 0 for k in COCO_PERSON}, **{k: 2 for k in COCO_BAGS}})
                lab = out / "labels" / split / (Path(name).stem + ".txt")
                lab.parent.mkdir(parents=True, exist_ok=True)
                lab.write_text("\n".join(lines) + ("\n" if lines else ""))
                counts[split] += 1
        print(f"SKU-110K: {counts['train']} train, {counts['val']} val images")
    else:
        print(f"  ! {sku} not found, no SKU-110K images used (download: python scripts/download_datasets.py sku110k)")

    # ---- CCTV frames with pseudo-labels (final only) ----
    if a.stage == "final":
        vids = manifest_videos(a.manifest, {"train", "val"})
        if vids and product_teacher is None:
            print("  ! no --product-teacher: CCTV frames skipped (their products would be unlabelled, "
                  "which teaches the model to ignore products). Train the product stage first.")
            vids = {}
        n_cctv = 0
        for k, (video, split) in enumerate(sorted(vids.items())):
            for fi, fr in frames(video, a.every, a.per_video):
                stem = f"cctv_{k:04d}_{Path(video).stem}_{fi:06d}"
                img = out / "images" / split / f"{stem}.jpg"
                img.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(img), fr)
                lines = teacher_boxes(teacher, fr, a.teacher_conf,
                                      {**{k2: 0 for k2 in COCO_PERSON}, **{k2: 2 for k2 in COCO_BAGS}})
                lines += teacher_boxes(product_teacher, fr, a.product_conf,
                                       {n.lower(): 1 for n in product_teacher.names.values()})
                lab = out / "labels" / split / f"{stem}.txt"
                lab.parent.mkdir(parents=True, exist_ok=True)
                lab.write_text("\n".join(lines) + ("\n" if lines else ""))
                counts[split] += 1
                n_cctv += 1
        print(f"CCTV frames (pseudo-labelled): {n_cctv} from {len(vids)} videos")

        if a.extra:
            ex = Path(a.extra)
            n_extra = 0
            for split in ("train", "val"):
                for img in sorted((ex / "images" / split).glob("*")):
                    link_or_copy(img, out / "images" / split / f"hand_{img.name}")
                    lab = ex / "labels" / split / (img.stem + ".txt")
                    dst = out / "labels" / split / f"hand_{img.stem}.txt"
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_text(lab.read_text() if lab.exists() else "")
                    counts[split] += 1
                    n_extra += 1
            print(f"hand-labelled extra: {n_extra} images")

    if not counts["train"] or not counts["val"]:
        raise SystemExit(f"not enough images (train={counts['train']}, val={counts['val']})")
    write_yaml(out, ["product"] if a.stage == "product" else FINAL_NAMES)
    print(f"wrote {out}/data.yaml  (train {counts['train']}, val {counts['val']} images)")
    if a.preview:
        preview(out, a.preview, FINAL_NAMES)


if __name__ == "__main__":
    main()
