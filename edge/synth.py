"""Synthetic COCO-17 skeleton sequences: the stand-in training data for ST-GCN.

No public dataset has retail concealment / fabric-tearing skeletons, and no
pretrained ST-GCN weights for these actions exist. So, as in Steps 3-5, we
generate stick-figure motion from hand-written action programs and SAY SO:
numbers measured on this data say the code works, not that it works in a shop.
Replace with keypoints extracted from your own labelled clips
(python -m edge.extract) before quoting any accuracy.

A body is a 3D stick figure in its own frame (l = its left, f = forward,
y = down, units of body height h), projected to the image with a view angle
theta (0 = facing the camera, +-90 deg = side view). Arms use 2-link IK so
bone lengths stay fixed. Each action is a list of steps: hold/move both wrists
to 3D targets over a duration, some with oscillation (tearing, pushing).

Classes and variants (hard negatives are on purpose in NORMAL):
  NORMAL       walk, browse (reach, inspect, put back), reach to basket,
               phone to pocket (no shelf reach), touch face, hold up garment,
               fold garment (slow apart/together), adjust own bag
  CONCEALMENT  reach shelf -> pocket / waistband / inside jacket / own bag (push in)
  DAMAGE       pull a garment apart fast and repeatedly; rip downwards
"""
import math

import numpy as np

from .skeleton import CLASSES, V

FPS = 15
# body proportions (fractions of height h), hip centre = origin, y down
SH_Y, NOSE_Y, KNEE_Y, ANK_Y = -0.30, -0.42, 0.24, 0.47
SH_W, HIP_W = 0.11, 0.07
UPPER, FORE = 0.165, 0.155

R = -1   # person's right side has negative l
REST = (0.15, 0.00, -0.02)          # (|l|, f, y) for one hand, mirrored per side


def _side(p, side):
    """(|l|, f, y) for the right (side=-1) or left (+1) hand."""
    return np.array([side * p[0], p[1], p[2]], np.float32)


def _smooth(a):
    return a * a * (3 - 2 * a)


# ------------------------------------------------------------------ action programs
def program(action, rng, variant=None):
    """-> (variant name, steps, key step index). A step: dict(d=seconds, L=target|fn, R=target|fn).
    Targets are (l, f, y). fn(tau, t_abs) -> target for oscillating steps."""
    j = lambda lo, hi: float(rng.uniform(lo, hi))
    hand = -1 if rng.random() < 0.7 else 1                     # right-handed most of the time
    other = -hand
    rest_h, rest_o = _side(REST, hand), _side(REST, other)
    shelf = np.array([hand * j(0.0, 0.15), j(0.25, 0.33), j(-0.50, -0.12)], np.float32)
    inspect = np.array([hand * j(0.0, 0.08), j(0.16, 0.24), j(-0.26, -0.14)], np.float32)
    steps, key = [], 0

    def add(d, L=None, R_=None):
        tgt = {hand: L, other: R_}
        steps.append({"d": d, "L": tgt[1], "R": tgt[-1]})

    if action == "NORMAL":
        v = variant or rng.choice(["walk", "browse", "basket", "phone_pocket", "touch_face", "hold_up", "fold", "adjust_bag",
                        "browse"])
        if v == "walk":
            add(j(1.5, 3.0), rest_h, rest_o)
        elif v == "browse":
            add(j(0.2, 0.6), rest_h, rest_o); add(j(0.4, 0.7), shelf, rest_o); add(j(0.5, 1.2), inspect, rest_o)
            add(j(0.4, 0.7), shelf, rest_o); add(j(0.3, 0.8), rest_h, rest_o)
        elif v == "basket":
            basket = _side((0.17, j(0.06, 0.12), j(-0.06, 0.0)), other)
            add(j(0.2, 0.5), rest_h, basket); add(j(0.4, 0.7), shelf, basket); add(j(0.3, 0.8), inspect, basket)
            add(j(0.4, 0.7), basket + np.float32([0, 0.03, -0.04]), basket); add(j(0.3, 0.6), rest_h, basket)
        elif v == "phone_pocket":                    # own phone/wallet: pocket without taking anything
            pk = _side((0.11, j(0.03, 0.07), j(-0.01, 0.03)), hand)
            add(j(0.3, 0.8), rest_h, rest_o); add(j(0.3, 0.6), pk, rest_o)
            add(j(0.3, 0.8), lambda tau, t, pk=pk: pk + np.float32([0, 0, 0.012 * math.sin(t * 9)]), rest_o)
            add(j(0.4, 0.9), np.float32([hand * 0.03, 0.2, -0.25]), rest_o)          # looks at phone
        elif v == "touch_face":
            add(j(0.3, 0.8), rest_h, rest_o); add(j(0.3, 0.6), np.float32([hand * 0.03, 0.08, -0.40]), rest_o)
            add(j(0.4, 1.0), np.float32([hand * 0.02, 0.09, -0.41]), rest_o); add(j(0.3, 0.7), rest_h, rest_o)
        elif v == "hold_up":
            hu = j(-0.40, -0.25)
            add(j(0.3, 0.6), rest_h, rest_o)
            add(j(0.4, 0.6), np.float32([hand * 0.13, 0.18, hu]), np.float32([other * 0.13, 0.18, hu]))
            add(j(0.8, 1.6), np.float32([hand * 0.14, 0.18, hu]), np.float32([other * 0.14, 0.18, hu]))
            add(j(0.3, 0.6), rest_h, rest_o)
        elif v == "fold":                            # slow, small apart/together: NOT tearing
            fq, A, y0 = j(0.4, 0.9), j(0.03, 0.07), j(-0.24, -0.12)
            osc = lambda s: (lambda tau, t: np.float32([s * (0.08 + A * (0.5 + 0.5 * math.sin(2 * math.pi * fq * t))),
                                                        0.18, y0 + 0.02 * math.sin(2 * math.pi * fq * t)]))
            add(j(0.3, 0.6), rest_h, rest_o)
            add(j(1.2, 2.2), osc(hand), osc(other)); add(j(0.3, 0.6), rest_h, rest_o)
        else:                                        # adjust own bag strap / zip, no reach first
            bag = _side((0.16, 0.04, j(-0.06, 0.0)), other)
            add(j(0.3, 0.8), rest_h, rest_o); add(j(0.4, 0.7), bag, bag + np.float32([0, 0.02, -0.03]))
            add(j(0.4, 0.8), bag + np.float32([0, 0.01, -0.01]), bag + np.float32([0, 0.02, -0.03]))
            add(j(0.3, 0.7), rest_h, rest_o)
        return v, steps, 0

    if action == "CONCEALMENT":
        v = variant or rng.choice(["pocket", "waistband", "jacket", "bag"])
        if v == "pocket":
            hide = _side((0.11, j(0.03, 0.08), j(-0.01, 0.03)), hand)
        elif v == "waistband":
            hide = np.float32([hand * j(-0.02, 0.04), j(0.07, 0.11), j(-0.07, -0.02)])
        elif v == "jacket":
            hide = np.float32([other * j(0.0, 0.06), j(0.06, 0.09), j(-0.24, -0.16)])
        else:
            hide = _side((0.16, j(0.03, 0.07), j(-0.05, 0.01)), other)
        helper = rest_o if v != "bag" else _side((0.14, 0.07, -0.05), other)   # other hand opens the bag
        look = rng.random() < 0.5            # quick glance / no inspection
        add(j(0.1, 0.5), rest_h, rest_o); add(j(0.35, 0.6), shelf, rest_o)
        if not look:
            add(j(0.2, 0.6), inspect, rest_o)
        add(j(0.25, 0.5), hide, helper)
        key = len(steps) - 1
        add(j(0.4, 0.8), lambda tau, t, h=hide: h + np.float32([0, 0.008 * math.sin(t * 12), 0.02 * math.sin(t * 10)]),
            helper)                                                       # push it in
        add(j(0.2, 0.6), rest_h, rest_o)
        return v, steps, key

    if action == "DAMAGE":
        v = variant or rng.choice(["pull_apart", "pull_apart", "rip_down"])
        fq, A, y0 = j(2.0, 4.0), j(0.08, 0.16), j(-0.28, -0.12)
        add(j(0.2, 0.5), rest_h, rest_o)
        grip = lambda s: np.float32([s * 0.05, 0.18, y0])
        add(j(0.3, 0.5), grip(hand), grip(other))
        key = len(steps)
        if v == "pull_apart":
            def osc(s, ph):
                return lambda tau, t: np.float32([s * (0.05 + A * abs(math.sin(math.pi * fq * t + ph))), 0.18,
                                                  y0 + 0.015 * math.sin(2 * math.pi * fq * t)])
            add(j(1.0, 2.0), osc(hand, 0.0), osc(other, j(-0.3, 0.3)))
        else:
            add(j(1.0, 2.0), grip(other) * np.float32([1, 1, 1]) + np.float32([other * 0.02, 0, 0]),
                None)
            steps[-1]["L" if hand == 1 else "R"] = (lambda tau, t, g=grip(hand): g + np.float32(
                [0, 0, A * abs(math.sin(math.pi * fq * t)) * 1.3]))
            # keep the other hand gripping
            steps[-1]["R" if hand == 1 else "L"] = grip(other)
        add(j(0.3, 0.6), rest_h, rest_o)
        return v, steps, key
    raise ValueError(action)


def wrists_at(steps, t, start=(None, None)):
    """Both wrist targets at time t (s) inside a program (smooth moves between steps)."""
    prev = [start[0] if start[0] is not None else _side(REST, 1), start[1] if start[1] is not None else _side(REST, -1)]
    t0 = 0.0
    for st in steps:
        out = []
        for k, side in (("L", 0), ("R", 1)):
            tgt = st[k]
            if tgt is None:
                tgt = prev[side]
            if callable(tgt):
                tgt = tgt(min(1.0, (t - t0) / st["d"]), t)
            out.append(np.asarray(tgt, np.float32))
        if t < t0 + st["d"]:
            a = _smooth(min(1.0, (t - t0) / max(0.25, st["d"] * 0.6)))
            return [prev[i] + (out[i] - prev[i]) * a for i in range(2)]
        prev = out
        t0 += st["d"]
    return prev


def duration(steps):
    return sum(s["d"] for s in steps)


# ------------------------------------------------------------------ body -> 17 keypoints
class Body:
    def __init__(self, rng, h=None, theta=None):
        self.h = h or float(rng.uniform(110, 260))
        self.theta = float(rng.uniform(-1.45, 1.45)) if theta is None else theta
        self.k = float(rng.uniform(0.92, 1.08))         # limb length variation
        self.w = float(rng.uniform(0.9, 1.12))          # shoulder width variation

    def project(self, p):
        """(l, f, y) -> image (dx, dy) relative to the hip centre, pixels."""
        c, s = math.cos(self.theta), math.sin(self.theta)
        return np.array([(p[0] * c + p[1] * s) * self.h, p[2] * self.h], np.float32)

    def arm(self, sh, wr):
        a, b = UPPER * self.k, FORE * self.k
        d = wr - sh
        n = float(np.linalg.norm(d))
        if n > (a + b) * 0.995:
            wr = sh + d / n * (a + b) * 0.995
            d, n = wr - sh, (a + b) * 0.995
        n = max(n, 1e-4)
        u = d / n
        x = (a * a - b * b + n * n) / (2 * n)
        hgt = math.sqrt(max(a * a - x * x, 0.0))
        bend = np.array([np.sign(sh[0]) * 0.6, -0.5, 0.6], np.float32)   # elbows go out, back and down
        bend = bend - u * float(bend @ u)
        bn = float(np.linalg.norm(bend))
        bend = bend / bn if bn > 1e-5 else np.array([0, 0, 1], np.float32)
        return sh + u * x + bend * hgt, wr

    def pose(self, root_xy, wL, wR, walk_phase=None, lean=0.0):
        """-> (17, 2) pixel coordinates."""
        P = np.zeros((V, 3), np.float32)
        P[5] = (SH_W * self.w, lean, SH_Y); P[6] = (-SH_W * self.w, lean, SH_Y)
        P[11] = (HIP_W * self.w, 0, 0); P[12] = (-HIP_W * self.w, 0, 0)
        P[0] = (0, 0.05 + lean, NOSE_Y)
        P[1] = (0.02, 0.04 + lean, NOSE_Y - 0.02); P[2] = (-0.02, 0.04 + lean, NOSE_Y - 0.02)
        P[3] = (0.045, 0.0 + lean, NOSE_Y - 0.01); P[4] = (-0.045, 0.0 + lean, NOSE_Y - 0.01)
        P[7], P[9] = self.arm(P[5], np.asarray(wL, np.float32) + np.float32([0, lean, 0]))
        P[8], P[10] = self.arm(P[6], np.asarray(wR, np.float32) + np.float32([0, lean, 0]))
        sw = 0.0 if walk_phase is None else math.sin(walk_phase)
        for side, (hp, kn, an) in ((1, (11, 13, 15)), (-1, (12, 14, 16))):
            s = sw * side
            P[kn] = (P[hp][0], 0.08 * s * self.k, KNEE_Y * self.k)
            P[an] = (P[hp][0], 0.16 * s * self.k - 0.02, ANK_Y * self.k - 0.03 * max(0.0, s))
        if walk_phase is not None:          # arms swing a little while walking
            P[9][1] -= 0.05 * sw; P[10][1] += 0.05 * sw
        out = np.stack([self.project(p) for p in P]) + np.asarray(root_xy, np.float32)
        return out


# ------------------------------------------------------------------ training samples
def sample(label, rng, T=30, fps=FPS, noise=0.006, drop=0.03):
    """One (T, 17, 3) window of class `label` (index into CLASSES) -> (seq, variant)."""
    action = CLASSES[label]
    body = Body(rng)
    v, steps, key = program(action, rng)
    D = duration(steps)
    n = int(math.ceil(D * fps)) + T
    t_key0 = sum(s["d"] for s in steps[:key])
    t_key1 = t_key0 + steps[key]["d"] if action != "NORMAL" else D
    # pick a window start so that the key step is inside it (for NORMAL: anywhere)
    if action == "NORMAL":
        start = float(rng.uniform(-0.3, max(0.0, D - T / fps) + 0.3))
    else:
        lo, hi = t_key1 + 0.15 - T / fps, t_key0 + 0.2
        start = float(rng.uniform(min(lo, hi), max(lo, hi)))
    walking = v == "walk"
    root = np.array([rng.uniform(150, 490), rng.uniform(170, 260)], np.float32)
    vel = np.array([rng.choice([-1, 1]) * rng.uniform(25, 70), rng.uniform(-8, 8)], np.float32) if walking else \
        np.array(rng.normal(0, 3, 2), np.float32)
    lean = float(rng.uniform(0.0, 0.05))
    seq = np.zeros((T, V, 3), np.float32)
    ph0 = rng.uniform(0, 6.28)
    for i in range(T):
        t = start + i / fps
        wl, wr = wrists_at(steps, max(0.0, t))
        r = root + vel * i / fps
        k = body.pose(r, wl, wr, walk_phase=(ph0 + t * 7.5) if walking else None, lean=lean)
        seq[i, :, :2] = k + rng.normal(0, noise * body.h, (V, 2))
        seq[i, :, 2] = rng.uniform(0.55, 1.0, V)
    if drop:
        m = rng.random((T, V)) < drop
        seq[m] = 0
    if rng.random() < 0.5:               # mirror (left/right handed, facing)
        from .skeleton import FLIP
        cx = seq[..., 0][seq[..., 2] > 0].mean() if (seq[..., 2] > 0).any() else 320
        seq = seq[:, FLIP]
        ok = seq[..., 2] > 0
        seq[..., 0][ok] = 2 * cx - seq[..., 0][ok]
    return seq, v


def dataset(n_per_class, seed=0, T=30):
    """-> X (N, T, 17, 3) raw pixels, y (N,), variants (N,)"""
    rng = np.random.default_rng(seed)
    X, y, var = [], [], []
    for c in range(len(CLASSES)):
        for _ in range(n_per_class):
            s, v = sample(c, rng, T)
            X.append(s); y.append(c); var.append(v)
    idx = rng.permutation(len(y))
    return np.stack(X)[idx], np.array(y)[idx], np.array(var)[idx]
