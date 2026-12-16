"""Keypoints -> numbers the classifier can learn from.

Per person and per pose step (15 a second by default):
  * the 22 body keypoints, moved so the person's hips are at (0, 0) and
    divided by the person's box height, so position in the frame and distance
    from the camera do not matter;
  * the visibility of each keypoint and whether a pose was found at all;
  * for each hand: distance from wrist to the same-side hip (pocket), to the
    middle of the torso (stomach, inside a jacket), height of the wrist above
    the shoulders (reaching a shelf), and sideways reach;
  * wrist speed (from one step to the next);
  * Step 4 context (optional): is this person holding a tracked product, is
    there a bag next to them, and is a wrist inside that bag box.

Then each person's sequence is cut into overlapping windows (2 s each) for the
LSTM.
"""
import json

import numpy as np

from .config import FLIP, K, N_KP, ActionConfig

BASE_NAMES = ([f"{n}_{a}" for n in [f"kp{i}" for i in range(N_KP)] for a in ("x", "y")] +
              [f"kp{i}_vis" for i in range(N_KP)] + ["pose_ok"] +
              [f"{s}_{f}" for s in ("l", "r") for f in ("wrist_hip", "wrist_torso", "wrist_above_sh", "wrist_reach")] +
              ["l_wrist_dx", "l_wrist_dy", "r_wrist_dx", "r_wrist_dy"])
CONTEXT_NAMES = ["held", "bag_near", "l_wrist_in_bag", "r_wrist_in_bag"]


def feature_names(cfg: ActionConfig):
    return BASE_NAMES + (CONTEXT_NAMES if cfg.use_context else [])


def _pt(kps, name, min_vis):
    p = kps[K[name]]
    return p[:2] if np.isfinite(p[0]) and p[2] >= min_vis else None


def _mid(a, b):
    if a is None or b is None:
        return a if b is None else b
    return (a + b) / 2


def frame_features(kps, box, bag, held, cfg: ActionConfig):
    """One step for one person. kps: (22, 3) pixels + visibility, or all NaN when
    no pose was found. box: person box. bag: nearest bag box or NaN. Returns a
    1-D array without the wrist speed (added per sequence)."""
    x1, y1, x2, y2 = box[:4]
    h = max(y2 - y1, 1.0)
    ok = bool(np.isfinite(kps[:, 0]).any())
    hip = _mid(_pt(kps, "l_hip", cfg.min_vis), _pt(kps, "r_hip", cfg.min_vis)) if ok else None
    sh = _mid(_pt(kps, "l_shoulder", cfg.min_vis), _pt(kps, "r_shoulder", cfg.min_vis)) if ok else None
    origin = hip if hip is not None else np.array([(x1 + x2) / 2, y1 + 0.55 * h])   # GUESS: hips ~55% down the box
    vis = np.where(np.isfinite(kps[:, 2]), kps[:, 2], 0.0)
    good = vis >= cfg.min_vis
    xy = np.where(good[:, None], (np.nan_to_num(kps[:, :2]) - origin) / h, 0.0)

    shoulder = sh if sh is not None else np.array([(x1 + x2) / 2, y1 + 0.25 * h])
    torso = (origin + shoulder) / 2
    eng = []
    for s in ("l", "r"):
        w = _pt(kps, f"{s}_wrist", cfg.min_vis) if ok else None
        hp = (_pt(kps, f"{s}_hip", cfg.min_vis) if ok else None)
        hp = hp if hp is not None else origin
        if w is None:
            eng += [1.0, 1.0, 0.0, 0.0]   # hand unseen: "far from pocket", neutral height and reach
        else:
            eng += [min(np.linalg.norm(w - hp) / h, 1.0), min(np.linalg.norm(w - torso) / h, 1.0),
                    (shoulder[1] - w[1]) / h, abs(w[0] - torso[0]) / h]
    feats = [xy.reshape(-1), vis.astype(np.float32), [float(ok)], eng, [0.0, 0.0, 0.0, 0.0]]
    if cfg.use_context:
        has_bag = bag is not None and np.isfinite(bag).all()
        inb = []
        for s in ("l", "r"):
            w = _pt(kps, f"{s}_wrist", cfg.min_vis) if ok else None
            if has_bag and w is not None:
                g = 0.2 * (bag[2] - bag[0])
                inb.append(float(bag[0] - g <= w[0] <= bag[2] + g and bag[1] - g <= w[1] <= bag[3] + g))
            else:
                inb.append(0.0)
        feats.append([float(held), float(has_bag)] + inb)
    return np.concatenate([np.asarray(f, np.float32).reshape(-1) for f in feats])


_VEL = [BASE_NAMES.index(n) for n in ("l_wrist_dx", "l_wrist_dy", "r_wrist_dx", "r_wrist_dy")]
_WRIST_XY = [BASE_NAMES.index(f"kp{K['l_wrist']}_x"), BASE_NAMES.index(f"kp{K['l_wrist']}_y"),
             BASE_NAMES.index(f"kp{K['r_wrist']}_x"), BASE_NAMES.index(f"kp{K['r_wrist']}_y")]


def add_speed(seq):
    """Fill in wrist speed (change per step) for a (T, F) sequence."""
    if len(seq) > 1:
        d = np.diff(seq[:, _WRIST_XY], axis=0)
        seen = seq[1:, _WRIST_XY] != 0
        seen &= seq[:-1, _WRIST_XY] != 0
        seq[1:, _VEL] = np.clip(np.where(seen, d, 0.0), -0.5, 0.5)
    return seq


def flip(seq):
    """Mirror image (left hand <-> right hand), used to double the training data."""
    out = seq.copy()
    n = N_KP
    xs, ys, vs = np.arange(n) * 2, np.arange(n) * 2 + 1, 2 * n + np.arange(n)
    out[:, xs] = -seq[:, xs[FLIP]]
    out[:, ys] = seq[:, ys[FLIP]]
    out[:, vs] = seq[:, vs[FLIP]]
    e0 = BASE_NAMES.index("l_wrist_hip")
    out[:, e0:e0 + 4], out[:, e0 + 4:e0 + 8] = seq[:, e0 + 4:e0 + 8], seq[:, e0:e0 + 4]
    v = _VEL
    out[:, v[0]], out[:, v[1]], out[:, v[2]], out[:, v[3]] = -seq[:, v[2]], seq[:, v[3]], -seq[:, v[0]], seq[:, v[1]]
    if seq.shape[1] > len(BASE_NAMES):
        c = len(BASE_NAMES) + 2
        out[:, c], out[:, c + 1] = seq[:, c + 1], seq[:, c]
    return out


# ----------------------------------------------------------------- per clip
def load_clip(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    return meta, {k: z[k] for k in z.files if k != "meta"}


def track_sequences(arrs, cfg: ActionConfig):
    """Cached rows of one clip -> {track_id: [(steps, (T, F) features), ...]}.
    A track with a gap longer than max_gap_s is split into pieces."""
    out = {}
    max_gap = max(1, int(round(cfg.max_gap_s * cfg.pose_fps)))
    min_len = max(2, int(round(cfg.min_track_s * cfg.pose_fps)))
    for tid in np.unique(arrs["tid"]):
        sel = np.where(arrs["tid"] == tid)[0]
        sel = sel[np.argsort(arrs["step"][sel], kind="stable")]
        steps = arrs["step"][sel]
        rows = [frame_features(arrs["kps"][i], arrs["box"][i], arrs["bag"][i], arrs["held"][i], cfg) for i in sel]
        pieces, cur_s, cur_r = [], [], []
        for s, r in zip(steps, rows):
            if cur_s and s - cur_s[-1] > max_gap:
                pieces.append((cur_s, cur_r))
                cur_s, cur_r = [], []
            while cur_s and s - cur_s[-1] > 1:   # short gap: repeat the last pose
                cur_s.append(cur_s[-1] + 1)
                cur_r.append(cur_r[-1])
            cur_s.append(int(s))
            cur_r.append(r)
        if cur_s:
            pieces.append((cur_s, cur_r))
        keep = [(np.array(s), add_speed(np.stack(r))) for s, r in pieces if len(s) >= min_len]
        if keep:
            out[int(tid)] = keep
    return out


def windows(seq, cfg: ActionConfig, stride=None):
    """(T, F) -> (n, W, F) overlapping windows and the index of each window's
    last step. Short sequences are padded at the start with their first row."""
    W = int(round(cfg.window_s * cfg.pose_fps))
    st = stride or max(1, int(round(cfg.stride_s * cfg.pose_fps)))
    if len(seq) < W:
        n = len(seq)
        seq = np.concatenate([np.repeat(seq[:1], W - n, 0), seq])
        return seq[None], np.array([n - 1])
    starts = list(range(0, len(seq) - W + 1, st))
    if starts[-1] != len(seq) - W:
        starts.append(len(seq) - W)
    return np.stack([seq[s:s + W] for s in starts]), np.array([s + W - 1 for s in starts])


def actor_track(arrs, seqs):
    """The person a pick / conceal label is about. Taking an item means reaching
    out to a shelf, so: the track with the most steps where a wrist is far from
    the torso, then the track seen longest. Other people in a theft clip are
    left out of training, because we do not know what they did."""
    cols = [BASE_NAMES.index("l_wrist_torso"), BASE_NAMES.index("r_wrist_torso")]
    best, key = None, None
    for tid, pieces in seqs.items():
        n = sum(len(s) for s, _ in pieces)
        reach = sum(int((f[:, cols].max(1) > 0.25).sum()) for _, f in pieces)   # GUESS: 0.25 of body height
        if key is None or (reach, n) > key:
            best, key = tid, (reach, n)
    return best
