"""Step 2: download the public datasets listed in configs/datasets.yaml.

Usage (from the repo root):
    python scripts/download_datasets.py --list
    python scripts/download_datasets.py shoplifting_kaggle ucf_crime_shoplifting
    python scripts/download_datasets.py sku110k          # ~13.6 GB, run on Colab/Kaggle if your disk is small
    python scripts/download_datasets.py all

Kaggle setup (once):
    1. kaggle.com -> Settings -> API -> "Create New Token" downloads kaggle.json
    2. Put it at ~/.kaggle/kaggle.json (Windows: C:\\Users\\<you>\\.kaggle\\kaggle.json)
       or set KAGGLE_USERNAME and KAGGLE_KEY environment variables.
    3. Open each dataset page once in the browser and accept its rules if asked.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from common import ROOT, VIDEO_EXT, IMAGE_EXT, load_config


def download_kaggle(name: str, cfg: dict) -> Path:
    try:
        import kagglehub
    except ImportError:
        sys.exit("kagglehub is not installed: pip install kagglehub")

    dest = ROOT / cfg["dest"]
    if dest.exists() and any(dest.iterdir()):
        print(f"[{name}] already in {dest}, skipping (delete the folder to re-download)")
        return dest

    print(f"[{name}] downloading kaggle dataset {cfg['slug']} ...")
    cache_path = Path(kagglehub.dataset_download(cfg["slug"]))
    print(f"[{name}] downloaded to cache {cache_path}")

    keep = [k.lower() for k in cfg.get("keep_only", [])]
    dest.mkdir(parents=True, exist_ok=True)
    copied = 0
    for src in cache_path.rglob("*"):
        if not src.is_file():
            continue
        relp = src.relative_to(cache_path)
        if keep and not any(k in p.lower() for p in relp.parts for k in keep):
            # Keep label CSVs that mention a kept class even outside its folder.
            if not (src.suffix.lower() == ".csv" and any(k in src.stem.lower() for k in keep)):
                continue
        out = dest / relp
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out)
        copied += 1
    print(f"[{name}] copied {copied} files to {dest}")
    if copied == 0:
        print(f"[{name}] WARNING: nothing matched keep_only={cfg.get('keep_only')}. "
              f"Look inside {cache_path} and fix configs/datasets.yaml.")
    return dest


def download_ultralytics(name: str, cfg: dict) -> Path:
    try:
        from ultralytics.data.utils import check_det_dataset
        from ultralytics.utils import SETTINGS
    except ImportError:
        sys.exit("ultralytics is not installed: pip install ultralytics")

    # Ultralytics puts datasets under its own datasets_dir; point it at data/raw.
    SETTINGS.update({"datasets_dir": str((ROOT / "data" / "raw").resolve())})
    print(f"[{name}] downloading via Ultralytics ({cfg.get('size_note', '')}) ...")
    info = check_det_dataset(cfg["yaml"], autodownload=True)
    print(f"[{name}] ready at {info.get('path')}")
    return Path(info.get("path", ROOT / cfg["dest"]))


def manual(name: str, cfg: dict) -> Path:
    dest = ROOT / cfg["dest"]
    dest.mkdir(parents=True, exist_ok=True)
    print(f"[{name}] manual download: open {cfg['url']} , download, and unzip into {dest}")
    return dest


def summarize(name: str, path: Path) -> None:
    if not path.exists():
        return
    vids = sum(1 for p in path.rglob("*") if p.suffix.lower() in VIDEO_EXT and p.is_file())
    imgs = sum(1 for p in path.rglob("*") if p.suffix.lower() in IMAGE_EXT)
    top = sorted(p.name for p in path.iterdir())[:10]
    print(f"[{name}] {vids} videos, {imgs} images. Top-level: {top}")


HANDLERS = {"kaggle": download_kaggle, "ultralytics": download_ultralytics, "manual": manual}


def main() -> None:
    cfg = load_config()["datasets"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help=f"dataset names or 'all': {', '.join(cfg)}")
    ap.add_argument("--list", action="store_true", help="show the configured datasets")
    args = ap.parse_args()

    if args.list or not args.names:
        for n, c in cfg.items():
            print(f"{n:<24} {c['source']:<12} {c.get('slug') or c.get('yaml') or c.get('url')}")
        return

    names = [n for n in cfg if cfg[n]["source"] != "manual"] if args.names == ["all"] else args.names
    for n in names:
        if n not in cfg:
            sys.exit(f"unknown dataset '{n}'. Options: {', '.join(cfg)}")
        path = HANDLERS[cfg[n]["source"]](n, cfg[n])
        summarize(n, path)


if __name__ == "__main__":
    main()
