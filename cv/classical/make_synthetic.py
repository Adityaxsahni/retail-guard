"""Make tiny cartoon clips so the pipeline can be smoke-tested before real
footage exists. The numbers they give mean nothing about real accuracy.

    python -m cv.classical.make_synthetic --out data/synthetic --per-class 6
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

W, H, FPS = 640, 360, 25


def shelf(rng):
    img = np.full((H, W, 3), 200, np.uint8)
    for y in (60, 140, 220):
        cv2.rectangle(img, (0, y), (W, y + 6), (90, 90, 90), -1)
        for x in range(20, W - 40, 55):
            c = tuple(int(v) for v in rng.integers(30, 230, 3))
            cv2.rectangle(img, (x, y - 40), (x + 35, y - 2), c, -1)
    return img


def person(img, cx, arm_to=None, hand_jitter=0):
    cv2.circle(img, (cx, 120), 18, (60, 80, 120), -1)
    cv2.ellipse(img, (cx, 210), (32, 70), 0, 0, 360, (40, 40, 140), -1)
    cv2.rectangle(img, (cx - 25, 270), (cx + 25, 350), (50, 50, 50), -1)
    hand = arm_to if arm_to else (cx + 30, 240 + hand_jitter)
    cv2.line(img, (cx + 20, 165), hand, (60, 80, 120), 10)


def clip(path, label, rng):
    bg = shelf(rng)
    item = (295 + int(rng.integers(-60, 60)), 100)   # item on the middle shelf
    n = FPS * 6
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    taken = False
    for f in range(n):
        img = bg.copy()
        cx = int(-60 + (W + 120) * f / n) if label == "normal" else None
        if label != "normal":
            # walk in (0-1.5 s), stand at the item (1.5-4.5 s), walk out
            stop = item[0] - 70
            if f < 1.5 * FPS:
                cx = int(-60 + (stop + 60) * f / (1.5 * FPS))
            elif f < 4.5 * FPS:
                cx = stop
            else:
                cx = int(stop + (W + 60 - stop) * (f - 4.5 * FPS) / (1.5 * FPS))
        t = f / FPS
        arm, jitter = None, 0
        if label in ("pick", "conceal") and 2.0 <= t < 3.0:
            arm = (item[0] + 15, item[1] - 15)  # reach to shelf
            taken = taken or t > 2.5
        if label == "conceal" and 3.0 <= t < 4.3:
            jitter = int(12 * np.sin(t * 25))   # hand working at the waist
            arm = (cx + 5, 235 + jitter)
        if label == "pick" and t >= 3.0 and taken:
            pass  # holds item, no pocket motion
        if not taken:
            cv2.rectangle(img, (item[0], item[1] - 40), (item[0] + 35, item[1] - 2), (0, 160, 0), -1)
        person(img, cx, arm, jitter)
        noise = rng.normal(0, 4, img.shape)
        vw.write(np.clip(img + noise, 0, 255).astype(np.uint8))
    vw.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--per-class", type=int, default=6)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    for label in ("normal", "pick", "conceal"):
        d = Path(a.out, label)
        d.mkdir(parents=True, exist_ok=True)
        for k in range(a.per_class):
            clip(d / f"{label}_{k:02d}.mp4", label, rng)
    print("wrote", 3 * a.per_class, "clips to", a.out)


if __name__ == "__main__":
    main()
