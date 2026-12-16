"""Make a fake keypoint cache (no video, no MediaPipe) to check that training,
evaluation and the clip decision work end to end before real clips exist.

    python -m cv.action.make_synthetic --out data/processed/keypoints_synth --clips 60
    python -m cv.action.train --cache data/processed/keypoints_synth --out runs/action_synth
    python -m cv.action.evaluate --model runs/action_synth/lstm.pt --out results/action_synth_lstm

Stick-figure motions, 15 steps a second, written in the same .npz format as
cv.action.extract:
  normal  : walk past, stand and look, check a phone, take the phone or wallet
            out of a pocket (hand at the pocket, but nothing was taken)
  pick    : reach to the shelf, hold the item in front to look at it, then
            keep holding it or put it back
  conceal : reach to the shelf, look, then hand to the hip pocket, the waist
            or into a bag next to the person, stay there, come back empty
Plus noise: keypoint jitter, missed poses, a noisy "holding" flag, other
shoppers walking by. These numbers only prove the code runs: they say nothing
about accuracy on real CCTV.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .config import K, LABELS, N_KP

FPS = 15.0
# rest pose: (x, y) relative to the hip centre, in units of person height; +x = person's right side in image
REST = {"l_shoulder": (-0.09, -0.30), "r_shoulder": (0.09, -0.30), "l_elbow": (-0.11, -0.15),
        "r_elbow": (0.11, -0.15), "l_wrist": (-0.11, -0.02), "r_wrist": (0.11, -0.02),
        "l_hip": (-0.05, 0.0), "r_hip": (0.05, 0.0), "l_knee": (-0.05, 0.22), "r_knee": (0.05, 0.22),
        "l_ankle": (-0.05, 0.42), "r_ankle": (0.05, 0.42), "l_heel": (-0.05, 0.44), "r_heel": (0.05, 0.44),
        "l_foot": (-0.07, 0.45), "r_foot": (0.07, 0.45)}
HAND = {"pinky": (0.01, 0.03), "index": (0.0, 0.035), "thumb": (-0.01, 0.025)}


def ease(a, b, n):
    t = (1 - np.cos(np.linspace(0, np.pi, max(n, 1)))) / 2
    return np.asarray(a)[None] + (np.asarray(b) - np.asarray(a))[None] * t[:, None]


def hold(p, n):
    return np.repeat(np.asarray(p, float)[None], max(n, 1), 0)


class Script:
    """Wrist path (n, 2) for the active hand, the other hand's path, and flags."""

    def __init__(self, rng):
        self.rng, self.wrist, self.held = rng, [], []

    def seg(self, path, held=0):
        self.wrist.append(path)
        self.held += [held] * len(path)

    def secs(self, lo, hi):
        return int(round(self.rng.uniform(lo, hi) * FPS))

    def at(self):
        return self.wrist[-1][-1] if self.wrist else np.array([0.11, -0.02])


def make_actor(label, side, rng):
    """Returns wrist path (T, 2) of the active hand (in the person's right-side frame),
    held flags, a variant name, and whether a bag is used."""
    s = Script(rng)
    rest = np.array([0.11, -0.02])
    shelf = np.array([rng.uniform(0.30, 0.42), rng.uniform(-0.48, -0.15)])
    look = np.array([rng.uniform(0.0, 0.08), rng.uniform(-0.22, -0.12)])
    s.seg(hold(rest, s.secs(0.3, 1.5)))
    bag = rng.random() < 0.3
    if label == "normal":
        variant = rng.choice(["stand", "phone", "pocket_out", "touch_shelf", "scratch"])
        if variant == "stand":
            s.seg(hold(rest, s.secs(2, 4)))
        elif variant == "phone":           # take phone out of pocket, look at it, keep it in hand
            pocket = np.array([0.07, rng.uniform(-0.01, 0.05)])
            s.seg(ease(rest, pocket, s.secs(0.4, 0.8)))
            s.seg(hold(pocket, s.secs(0.4, 0.8)))
            s.seg(ease(pocket, look, s.secs(0.4, 0.8)))
            s.seg(hold(look, s.secs(1.5, 3)))
        elif variant == "pocket_out":      # hand into pocket for wallet, then holds it up
            pocket = np.array([0.07, rng.uniform(-0.01, 0.05)])
            s.seg(ease(rest, pocket, s.secs(0.4, 0.8)))
            s.seg(hold(pocket, s.secs(0.5, 1.2)))
            s.seg(ease(pocket, look, s.secs(0.4, 0.7)))
            s.seg(hold(look, s.secs(0.5, 1.0)))
            s.seg(ease(look, rest, s.secs(0.4, 0.7)))
        elif variant == "touch_shelf":     # touch / point at the shelf without taking anything
            s.seg(ease(rest, shelf, s.secs(0.5, 1.0)))
            s.seg(hold(shelf, s.secs(0.2, 0.5)))
            s.seg(ease(shelf, rest, s.secs(0.5, 1.0)))
        else:                              # quick scratch at the hip
            hip = np.array([0.06, 0.01])
            s.seg(ease(rest, hip, s.secs(0.3, 0.5)))
            s.seg(hold(hip, s.secs(0.1, 0.3)))
            s.seg(ease(hip, rest, s.secs(0.3, 0.5)))
    else:
        s.seg(ease(rest, shelf, s.secs(0.5, 1.0)))
        s.seg(hold(shelf, s.secs(0.2, 0.5)))
        s.seg(ease(shelf, look, s.secs(0.5, 1.0)), 1)
        s.seg(hold(look, s.secs(0.5, 2.0)) + rng.normal(0, 0.005, 2), 1)
        if label == "pick":
            variant = rng.choice(["keep", "put_back", "basket"])
            if variant == "keep":
                s.seg(ease(look, rest + [0.0, -0.05], s.secs(0.5, 1.0)), 1)
                s.seg(hold(rest + [0.0, -0.05], s.secs(1, 2)), 1)
            elif variant == "put_back":
                s.seg(ease(look, shelf, s.secs(0.5, 1.0)), 1)
                s.seg(hold(shelf, s.secs(0.2, 0.5)))
                s.seg(ease(shelf, rest, s.secs(0.5, 1.0)))
            else:                          # into a basket held low in front
                basket = np.array([0.02, rng.uniform(0.08, 0.14)])
                s.seg(ease(look, basket, s.secs(0.5, 0.9)), 1)
                s.seg(hold(basket, s.secs(0.2, 0.5)))
                s.seg(ease(basket, rest, s.secs(0.4, 0.8)))
        else:
            variant = rng.choice(["pocket", "waist", "bag"])
            bag = bag or variant == "bag"
            spot = {"pocket": np.array([0.07, rng.uniform(-0.01, 0.06)]),
                    "waist": np.array([rng.uniform(-0.02, 0.03), rng.uniform(-0.12, -0.04)]),
                    "bag": np.array([rng.uniform(0.14, 0.20), rng.uniform(-0.02, 0.06)])}[variant]
            # quick look around before hiding, then hide and keep the hand there
            s.seg(ease(look, spot, s.secs(0.3, 0.7)), 1)
            s.seg(hold(spot, s.secs(0.6, 1.5)) + rng.normal(0, 0.004, (1, 2)))
            s.seg(ease(spot, rest, s.secs(0.4, 0.8)))
    s.seg(hold(rest, s.secs(0.3, 1.5)))
    path = np.concatenate(s.wrist)
    if side == "l":
        path = path * [-1, 1]
    return path, np.array(s.held, np.int8), str(variant), bag


def body(wrist_l, wrist_r, h, hip_xy, sway, rng, vis_drop):
    """Full 22-point skeleton in pixels for one step."""
    pts = {k: np.array(v, float) for k, v in REST.items()}
    pts["l_wrist"], pts["r_wrist"] = wrist_l, wrist_r
    for s in ("l", "r"):
        sh, w = pts[f"{s}_shoulder"], pts[f"{s}_wrist"]
        mid = (sh + w) / 2
        out = np.array([-0.03 if s == "l" else 0.03, 0.02])
        pts[f"{s}_elbow"] = mid + out
        for k, (dx, dy) in HAND.items():
            pts[f"{s}_{k}"] = w + [dx if s == "r" else -dx, dy]
    kps = np.zeros((N_KP, 3), np.float32)
    for k, i in K.items():
        p = pts[k] + [sway, 0] + rng.normal(0, 0.008, 2)
        kps[i, :2] = hip_xy + p * h
        kps[i, 2] = rng.uniform(0.6, 1.0) if rng.random() > vis_drop else rng.uniform(0.0, 0.3)
    return kps


def make_clip(label, rng, W=640, H=360):
    side = rng.choice(["l", "r"])
    path, held, variant, has_bag = make_actor(label, side, rng)
    T = len(path)
    h = rng.uniform(150, 300)
    hip = np.array([rng.uniform(0.25, 0.75) * W, rng.uniform(0.45, 0.6) * H])
    walk = rng.random() < 0.25          # actor walks in slowly
    other_rest = np.array([-0.11, -0.02]) if side == "r" else np.array([0.11, -0.02])
    rows = []
    bag_box = None
    if has_bag:
        bx = hip[0] + (0.17 if side == "r" else -0.17) * h
        bag_box = np.array([bx - 0.06 * h, hip[1] - 0.06 * h, bx + 0.06 * h, hip[1] + 0.10 * h], np.float32)
    lab_held = held.copy()
    if label != "normal" and rng.random() < 0.3:
        lab_held[:] = 0                 # detector never saw the product
    lab_held = np.where(rng.random(T) < 0.08, 1 - lab_held, lab_held)
    for t in range(T):
        hp = hip + ([(t - T) * 0.004 * h, 0] if walk else [0, 0])
        sway = 0.01 * np.sin(t / 5.0)
        wl, wr = (path[t], other_rest) if side == "l" else (other_rest, path[t])
        if rng.random() < 0.06:
            kps = np.full((N_KP, 3), np.nan, np.float32)
        else:
            kps = body(np.asarray(wl), np.asarray(wr), h, hp, sway, rng, 0.05)
        box = np.array([hp[0] - 0.18 * h, hp[1] - 0.55 * h, hp[0] + 0.18 * h, hp[1] + 0.45 * h], np.float32)
        box += rng.normal(0, 0.01 * h, 4).astype(np.float32)
        rows.append((t, 1, kps, box, bag_box if bag_box is not None else np.full(4, np.nan, np.float32),
                     int(lab_held[t])))
    if rng.random() < 0.4:              # another shopper walks past, arms swinging
        t0, n, h2 = int(rng.integers(0, max(1, T - 20))), int(rng.integers(20, 50)), rng.uniform(150, 280)
        x0, dirn, y = rng.uniform(0, W), rng.choice([-1, 1]), rng.uniform(0.45, 0.6) * H
        for k in range(n):
            if t0 + k >= T:
                break
            hp = np.array([x0 + dirn * k * 6.0, y])
            sw = 0.06 * np.sin(k / 2.5)
            kps = body(np.array([-0.11 + sw, -0.02]), np.array([0.11 - sw, -0.02]), h2, hp, 0, rng, 0.05)
            box = np.array([hp[0] - 0.18 * h2, hp[1] - 0.55 * h2, hp[0] + 0.18 * h2, hp[1] + 0.45 * h2], np.float32)
            rows.append((t0 + k, 2, kps, box, np.full(4, np.nan, np.float32), 0))
    return rows, T, variant


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/processed/keypoints_synth")
    ap.add_argument("--clips", type=int, default=60, help="clips per label")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for lab in LABELS:
        for k in range(a.clips):
            rows, T, variant = make_clip(lab, rng)
            split = "train" if k < 0.6 * a.clips else ("val" if k < 0.8 * a.clips else "test")
            name = f"synth_{lab}_{k:03d}_{variant}"
            meta = {"name": name, "clip": "synthetic", "label": lab, "split": split, "fps": FPS, "frames": T,
                    "pose_fps": FPS, "pose_model": "synthetic", "weights": "synthetic", "machine": "synthetic data",
                    "timing": {s: 0.0 for s in ("decode", "detect", "track", "logic", "pose")},
                    "variant": variant}
            np.savez_compressed(out / f"{name}.npz", meta=json.dumps(meta),
                                step=np.array([r[0] for r in rows], np.int32),
                                tid=np.array([r[1] for r in rows], np.int32),
                                kps=np.stack([r[2] for r in rows]), box=np.stack([r[3] for r in rows]),
                                bag=np.stack([r[4] for r in rows]), held=np.array([r[5] for r in rows], np.int8))
    print(f"wrote {3 * a.clips} synthetic keypoint clips to {out}")


if __name__ == "__main__":
    main()
