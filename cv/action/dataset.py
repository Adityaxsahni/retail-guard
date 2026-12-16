"""Read the keypoint cache, split clips, cut windows, and turn window
probabilities into one clip label (same three labels as Steps 3 and 4)."""
import itertools
import random
from pathlib import Path

import numpy as np

from cv.classical.rules import metrics
from .config import LABELS, ActionConfig
from .features import actor_track, feature_names, load_clip, track_sequences, windows


def load_cache(cache_dir, cfg: ActionConfig, val_frac=0.2, seed=42):
    """Returns a list of clip dicts: meta, seqs {tid: [(steps, feats)]}, actor, label, split."""
    clips = []
    for p in sorted(Path(cache_dir).glob("*.npz")):
        meta, arrs = load_clip(p)
        seqs = track_sequences(arrs, cfg) if len(arrs["tid"]) else {}
        clips.append({"file": str(p), "meta": meta, "name": meta["name"], "label": meta["label"],
                      "split": meta.get("split") or "train", "seqs": seqs, "actor": actor_track(arrs, seqs)})
    # no val clips given? hold out val_frac of the train clips per label (fixed seed)
    if clips and not any(c["split"] == "val" for c in clips):
        rng = random.Random(seed)
        for lab in LABELS:
            tr = [c for c in clips if c["split"] == "train" and c["label"] == lab]
            rng.shuffle(tr)
            for c in tr[:int(round(len(tr) * val_frac)) if len(tr) > 2 else 0]:
                c["split"] = "val"
    return clips


def clip_windows(clip, cfg: ActionConfig, actor_only=True):
    """Windows used for TRAINING: the actor's track (or every track in a normal
    clip, since nobody there did anything). Returns (X, y)."""
    tids = list(clip["seqs"]) if (clip["label"] == "normal" or not actor_only) else \
        ([clip["actor"]] if clip["actor"] is not None else [])
    Xs = [windows(f, cfg)[0] for t in tids for _, f in clip["seqs"][t]]
    if not Xs:
        return None, None
    X = np.concatenate(Xs)
    return X, np.full(len(X), LABELS.index(clip["label"]))


def split_windows(clips, split, cfg):
    X, y = [], []
    for c in clips:
        if c["split"] == split:
            a, b = clip_windows(c, cfg)
            if a is not None:
                X.append(a)
                y.append(b)
    n_f = len(feature_names(cfg))
    W = int(round(cfg.window_s * cfg.pose_fps))
    return (np.concatenate(X) if X else np.zeros((0, W, n_f), np.float32),
            np.concatenate(y) if y else np.zeros(0, int))


def _smooth(p, k):
    if k <= 1 or len(p) < 2:
        return p
    ker = np.ones(min(k, len(p))) / min(k, len(p))
    return np.stack([np.convolve(p[:, j], ker, mode="same") for j in range(p.shape[1])], 1)


def clip_timeline(clip, model, cfg: ActionConfig):
    """Every person, every window: {tid: (step of window end, smoothed probs (n, 3))}."""
    out = {}
    for tid, pieces in clip["seqs"].items():
        st, ps = [], []
        for steps, f in pieces:
            X, ends = windows(f, cfg)
            ps.append(_smooth(model.predict_proba(X), cfg.smooth))
            st.append(steps[ends])
        out[tid] = (np.concatenate(st), np.concatenate(ps))
    return out


def clip_scores(timeline):
    """Highest P(conceal) and P(pick) over all people and windows, and who/when."""
    best = {"conceal": (0.0, None, None), "pick": (0.0, None, None)}
    for tid, (steps, p) in timeline.items():
        for lab in ("conceal", "pick"):
            j = int(np.argmax(p[:, LABELS.index(lab)]))
            v = float(p[j, LABELS.index(lab)])
            if v > best[lab][0]:
                best[lab] = (v, tid, int(steps[j]))
    return best


def decide(scores, rules):
    if scores["conceal"][0] >= rules["conceal_p"]:
        return "conceal"
    if scores["pick"][0] >= rules["pick_p"]:
        return "pick"
    return "normal"


def fit_rules(scored, base):
    """scored: list of (scores, true label). Best macro F1, ties -> fewer false
    alarms, then fewer false staff alerts; the hand-set values win ties."""
    grid = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]

    def key(r):
        m = metrics([y for _, y in scored], [decide(s, r) for s, _ in scored])
        return (m["macro_f1"], -(m["false_alarm_rate"] or 0.0), -(m["false_alert_rate_conceal"] or 0.0))

    best, bk = dict(base), key(base)
    for c, p in itertools.product(grid, grid):
        r = {"conceal_p": c, "pick_p": p}
        k = key(r)
        if k > bk:
            best, bk = r, k
    return best
