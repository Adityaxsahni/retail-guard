"""Run detector + tracker + interaction logic over one clip."""
import time

import cv2
import numpy as np

from .config import DeepConfig
from .interactions import InteractionTracker


def blur_heads(img, persons, head_frac):
    """Privacy: blur the top part of every person box in frames that get saved."""
    H, W = img.shape[:2]
    for p in persons:
        x1, y1, x2, y2 = (int(v) for v in p[:4])
        y2h = y1 + int(head_frac * (y2 - y1))
        x1, y1, x2, y2h = max(0, x1), max(0, y1), min(W, x2), min(H, y2h)
        if x2 - x1 > 2 and y2h - y1 > 2:
            roi = img[y1:y2h, x1:x2]
            k = max(3, (min(roi.shape[:2]) // 3) | 1)
            img[y1:y2h, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
    return img


def draw(img, tracks, it: InteractionTracker, cfg: DeepConfig):
    if cfg.blur_heads:
        blur_heads(img, tracks["person"], cfg.head_frac)
    for b in tracks["bag"]:
        x1, y1, x2, y2 = (int(v) for v in b[:4])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 140, 255), 1)
    for p in tracks["person"]:
        x1, y1, x2, y2, pid = (int(v) for v in p[:5])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 2)
        n = len(it.cart.get(pid, []))
        cv2.putText(img, f"Customer {pid}  cart:{n}", (x1, max(12, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 2)
    for q in tracks["product"]:
        x1, y1, x2, y2, qid = (int(v) for v in q[:5])
        st = it.products.get(qid, {})
        held = st.get("holder") is not None
        col = (255, 0, 255) if held else (255, 140, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2 if held else 1)
    recent = [e for e in it.events[-3:] if it.f - e["frame"] < 2 * it.fps]
    for k, e in enumerate(recent):
            y = 24 + 22 * k
            col = (0, 0, 255) if e["type"] == "conceal" else (255, 255, 255)
            cv2.putText(img, f"{e['type'].upper()}: customer {e['person']} t={e['t']}s", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    return img


def process_clip(path, cfg: DeepConfig, detector, vis_path=None, max_frames=None,
                 start_frame=0, end_frame=None, rules=None):
    """Returns (features, timing, series, interaction_tracker, track_rows)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps > 120 or fps < 1:
        fps = 25.0
    if start_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    seg_len = None if end_frame is None else end_frame - start_frame + 1  # end is inclusive

    detector.reset(fps)
    it = InteractionTracker(cfg, fps, rules)
    t = {"decode": 0.0, "detect": 0.0, "track": 0.0, "logic": 0.0}
    writer, rows, n = None, [], 0
    t_start = time.perf_counter()
    while True:
        if (max_frames and n >= max_frames) or (seg_len and n >= seg_len):
            break
        a = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            break
        t["decode"] += 1000 * (time.perf_counter() - a)
        tracks, tm = detector.step(frame)
        t["detect"] += tm["detect"]
        t["track"] += tm["track"]
        a = time.perf_counter()
        it.update(tracks)
        t["logic"] += 1000 * (time.perf_counter() - a)
        for name in ("person", "product"):
            for r in tracks[name]:
                rows.append([n, name, int(r[4])] + [round(float(v), 1) for v in r[:4]] + [round(float(r[5]), 3)])
        if vis_path:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(vis_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(draw(frame, tracks, it, cfg))
        n += 1
    total = time.perf_counter() - t_start
    cap.release()
    if writer:
        writer.release()
    feats, series = it.finish()
    timing = {k: v / max(n, 1) for k, v in t.items()}
    timing["fps"] = n / total if total > 0 else 0.0
    return feats, timing, series, it, rows
