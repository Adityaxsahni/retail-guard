"""PoseLift: real shoplifting CCTV, as pose tracks (no video, no faces).

PoseLift (Rahman et al., WACV 2025, https://github.com/TeCSAR-UNCC/PoseLift) was
recorded by six ceiling cameras in a US retail store at 1080p, 15 fps. The
authors released only YOLOv8 + ByteTrack + HRNet COCO-17 keypoints per person
and a 0/1 shoplifting label per frame. That is the same skeleton and frame rate
our edge pipeline uses (YOLOv8-pose at 15 fps), so the windows drop straight
into edge.train / edge.train_real.

Get the data (about 8 MB zipped): open
https://drive.google.com/drive/folders/1aEkENZlVE4ZvF_BZXV1VJOwuiXQq6trn,
open Pickle_files, "Download all", unzip so that you have
data/raw/poselift/Pickle_files/{Train,Test,GT}/.

Format notes (checked on the files, not in their README):
  * <cam>_<video>.pkl = {frame: {person_id: [box x1 y1 x2 y2, kpts (17, 3)]}}
  * keypoint columns are (y, x, conf), not (x, y, conf): we swap them;
  * Train/ = 104 normal videos (no shoplifting at all), Test/ = 47 videos
    (41 with shoplifting), GT/<name>.npy = per-frame labels for Test/;
  * the frame label says THAT someone is shoplifting, not WHO. When several
    people are in a labelled frame we cannot tell the thief from a bystander.

The pickles come from a third party, so they are read with an unpickler that
only allows numpy arrays (a normal pickle.load can run arbitrary code).
"""
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .skeleton import V

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "data" / "raw" / "poselift" / "Pickle_files"
FPS = 15
_ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
            ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"),
            ("numpy._core.multiarray", "scalar")}


class _NumpyOnly(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name} from a dataset pickle")


def safe_load(path):
    with open(path, "rb") as f:
        return _NumpyOnly(f).load()


@dataclass
class Track:
    video: str                 # e.g. "Test/1_222"
    pid: int
    start: int                 # first frame index
    kpts: np.ndarray           # (F, 17, 3) pixel x, y, conf; missing frames conf 0
    labels: np.ndarray         # (F,) 0/1 frame label of the VIDEO at those frames
    alone: np.ndarray = field(default=None)   # (F,) bool: only person in the frame

    @property
    def frames(self):
        return np.arange(self.start, self.start + len(self.kpts))


@dataclass
class Video:
    name: str
    split: str                 # "Train" (all normal) or "Test" (labelled)
    n_frames: int
    labels: np.ndarray         # (n_frames,)
    tracks: list

    @property
    def shoplifting(self):
        return bool(self.labels.any())


def load_video(pkl, labels=None):
    pkl = Path(pkl)
    d = safe_load(pkl)
    n = max(d) + 1 if d else 0
    if labels is not None:
        n = max(n, len(labels))
        lab = np.zeros(n, np.int8)
        lab[:len(labels)] = labels
    else:
        lab = np.zeros(n, np.int8)
    count = np.zeros(n, int)
    per = {}
    for f, people in d.items():
        count[f] = len(people)
        for pid, (box, k) in people.items():
            per.setdefault(int(pid), {})[int(f)] = np.asarray(k, np.float32)[:, [1, 0, 2]]   # (y,x,c) -> (x,y,c)
    tracks = []
    for pid, fr in sorted(per.items()):
        a, b = min(fr), max(fr)
        k = np.zeros((b - a + 1, V, 3), np.float32)
        for f, kp in fr.items():
            k[f - a] = kp
        idx = np.arange(a, b + 1)
        tracks.append(Track(f"{pkl.parent.name}/{pkl.stem}", pid, a, k, lab[idx], count[idx] <= 1))
    return Video(f"{pkl.parent.name}/{pkl.stem}", pkl.parent.name, n, lab, tracks)


def load_all(root=DEFAULT_DIR):
    root = Path(root)
    if not (root / "Train").is_dir():
        raise SystemExit(f"PoseLift not found under {root}. See the download steps at the top of edge/poselift.py.")
    vids = []
    for split in ("Train", "Test"):
        for p in sorted((root / split).glob("*.pkl")):
            gt = root / "GT" / f"{p.stem}.npy"
            lab = np.load(gt) if (split == "Test" and gt.is_file()) else None
            vids.append(load_video(p, lab))
    return vids


def windows(track, T=30, hop=5, pos_frac=0.5, pad_short=True):
    """Fixed-length windows of one track -> list of (kpts (T,17,3), label 0/1, frac_labelled, end_frame, alone).

    Label 1 (CONCEALMENT) when at least `pos_frac` of the window's frames are
    labelled shoplifting. Tracks shorter than T (PoseLift has 1-2 s clips) are
    padded by repeating their last pose, as the live detector would only see
    the person standing still before/after.
    """
    k, lab, alone = track.kpts, track.labels, track.alone
    F = len(k)
    if F < T:
        if not pad_short or F < T // 2:
            return []
        pad = T - F
        k = np.concatenate([k, np.repeat(k[-1:], pad, 0)])
        lab = np.concatenate([lab, np.repeat(lab[-1:], pad)])
        alone = np.concatenate([alone, np.repeat(alone[-1:], pad)])
        F = T
    out = []
    starts = list(range(0, F - T + 1, hop))
    if starts[-1] != F - T:
        starts.append(F - T)
    for s in starts:
        frac = float(lab[s:s + T].mean())
        out.append((k[s:s + T], int(frac >= pos_frac), frac, track.start + min(s + T, len(track.kpts)) - 1,
                    bool(alone[s:s + T].all())))
    return out


def summary(vids):
    n_frames = sum(v.n_frames for v in vids)
    pos = sum(int(v.labels.sum()) for v in vids)
    return {"videos": len(vids), "shoplifting_videos": sum(v.shoplifting for v in vids),
            "normal_videos": sum(not v.shoplifting for v in vids), "frames": n_frames,
            "shoplifting_frames": pos, "minutes": round(n_frames / FPS / 60, 1),
            "tracks": sum(len(v.tracks) for v in vids)}
