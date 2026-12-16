"""Shared paths, label names and small helpers for the data scripts."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "datasets.yaml"
OWN_CLIPS = ROOT / "data" / "own_clips"
LABELS_CSV = ROOT / "data" / "labels" / "own_clips.csv"
MANIFEST_CSV = ROOT / "data" / "processed" / "manifest.csv"

LABELS = ("normal", "pick", "conceal")
SCENARIOS = ("normal_buy", "pick_putback", "hide_bag", "hide_pocket", "other")

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}

LABEL_COLUMNS = [
    "clip_id",      # file name without extension, unique
    "file",         # path relative to the repo root
    "label",        # normal | pick | conceal
    "start_frame",  # first frame of the action (inclusive)
    "end_frame",    # last frame of the action (inclusive)
    "fps",          # frames per second of the file, to convert to seconds
    "scenario",     # what the clip was recorded to show (see SCENARIOS)
    "camera",       # camera id or angle, e.g. cam1_top
    "notes",
    "labeled_by",
]


def load_config() -> dict:
    with open(CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)


def rel(path: Path) -> str:
    """Path relative to the repo root, with forward slashes (works on Windows too)."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def map_label(path: str, label_map: dict[str, str]) -> str | None:
    """Return our label for a dataset file from keywords in its path."""
    low = path.lower()
    # Longer keywords first so "non_shoplifting" matches "non_shoplift", not "shoplift".
    for key in sorted(label_map, key=len, reverse=True):
        if key.lower() in low:
            return label_map[key]
    return None
