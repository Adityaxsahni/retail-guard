"""Classical (hand-crafted) side of the comparison on keypoints.

  rule_scores(seq)  -> (conceal, damage) scores from two hand-written rules
                       (thresholds fitted on the validation split, nothing learned)
  handcrafted(seq)  -> 40 motion statistics per window for a random forest

Both take a normalised (T, 17, 3) window (edge.skeleton.normalize), so they
see exactly what ST-GCN sees.
"""
import numpy as np

from .skeleton import L_HIP, L_SH, L_WR, R_HIP, R_SH, R_WR

ELBOWS = ((5, 7, 9), (6, 8, 10))


def _wrist_tracks(s):
    out = []
    for wr, hip in ((L_WR, L_HIP), (R_WR, R_HIP)):
        p = s[:, wr, :2]
        ok = s[:, wr, 2] > 0
        if ok.sum() >= 2 and not ok.all():
            idx = np.arange(len(s))
            p = np.stack([np.interp(idx, idx[ok], p[ok, k]) for k in range(2)], 1)
        out.append((p, s[:, hip, :2]))
    return out


def rule_scores(s):
    """Conceal rule: a hand went far from the hip (shelf reach, > ~1.1 torso
    lengths), then spent >= 5 frames near a pocket / waist / chest / bag spot
    (< 0.55 torso from a hip, or near the torso centre line).
    Damage rule: both hands in front of the torso, close-ish, and the distance
    between them changes fast and back and forth (speed x direction changes)."""
    T = len(s)
    conceal = 0.0
    for p, hip in _wrist_tracks(s):
        d = np.linalg.norm(p, axis=1)                     # distance to hip centre (origin)
        for t in range(2, T - 4):
            if d[:t].max() > 1.1:
                near = (np.minimum(np.linalg.norm(p[t:] - hip[t:], axis=1),
                                   np.linalg.norm(p[t:] - [0, -0.4], axis=1)) < 0.55)
                if near.sum() >= 5:
                    conceal = max(conceal, float(d[:t].max() - 1.1 + near.mean()))
                    break
    (pl, _), (pr, _) = _wrist_tracks(s)
    sep = np.abs(pl[:, 0] - pr[:, 0])
    front = ((pl[:, 1] < 0.2) & (pr[:, 1] < 0.2) & (pl[:, 1] > -1.3) & (pr[:, 1] > -1.3)).mean()
    ds = np.diff(sep)
    flips = (np.diff(np.sign(ds[np.abs(ds) > 0.02])) != 0).sum() if len(ds) > 2 else 0
    damage = float(front * np.abs(ds).mean() * flips)
    return conceal, damage


def handcrafted(s):
    f = []
    tracks = _wrist_tracks(s)
    for p, hip in tracks:
        d = np.linalg.norm(p, axis=1)
        dh = np.linalg.norm(p - hip, axis=1)
        v = np.linalg.norm(np.diff(p, axis=0), axis=1)
        f += [d.min(), d.max(), d.mean(), d.std(), d[-8:].mean(), dh.min(), dh[-8:].mean(), dh.std(),
              v.mean(), v.max(), v.std(), p[:, 1].min(), p[:, 1].mean(), p[-8:, 1].mean(),
              int(np.argmax(d)) / len(d)]
    (pl, _), (pr, _) = tracks
    sep = np.abs(pl[:, 0] - pr[:, 0])
    ds = np.diff(sep)
    f += [sep.mean(), sep.std(), np.abs(ds).mean(), np.abs(ds).max(),
          float((np.diff(np.sign(ds[np.abs(ds) > 0.02])) != 0).sum()) if len(ds) > 2 else 0.0]
    for sh, el, wr in ELBOWS:
        a = s[:, sh, :2] - s[:, el, :2]
        b = s[:, wr, :2] - s[:, el, :2]
        cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-6)
        f += [cos.mean(), cos.std()]
    sh_w = np.abs(s[:, L_SH, 0] - s[:, R_SH, 0]).mean()
    f += [sh_w, float((s[..., 2] > 0).mean())]
    f += list(rule_scores(s))
    return np.array(f, np.float32)
