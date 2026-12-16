"""Run the classical pipeline over one clip and reduce it to a few numbers."""
import time

import cv2
import numpy as np

from .config import Config
from .detectors import Foreground, HOGPeople, edges, motion_mask, preprocess


def _clip_box(x1, y1, x2, y2, w, h):
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w, int(x2)), min(h, int(y2))
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def zones(box, shape, cfg: Config):
    """Reach zones (left and right of the body) and the pocket zone, as x1,y1,x2,y2."""
    H, W = shape[:2]
    x, y, w, h = box
    ry1, ry2 = y + cfg.reach_y[0] * h, y + cfg.reach_y[1] * h
    out = cfg.reach_out * w
    left = _clip_box(x - out, ry1, x + 0.15 * w, ry2, W, H)
    right = _clip_box(x + 0.85 * w, ry1, x + w + out, ry2, W, H)
    pocket = _clip_box(x + cfg.pocket_x[0] * w, y + cfg.pocket_y[0] * h,
                       x + cfg.pocket_x[1] * w, y + cfg.pocket_y[1] * h, W, H)
    return [z for z in (left, right) if z], pocket


def _frac(mask, z):
    if z is None:
        return 0.0
    x1, y1, x2, y2 = z
    roi = mask[y1:y2, x1:x2]
    return float(np.count_nonzero(roi)) / roi.size if roi.size else 0.0


def pocket_after_reach(reach, pocket, fps, reach_thresh, window_s):
    """Sustained pocket motion after a reach: the highest mean pocket motion over
    any window_s-second window that starts at a reach frame. A mean (not a peak)
    so that one arm swing back to the side does not count; hiding takes a while."""
    win = max(1, int(window_s * fps))
    best = 0.0
    for i in np.flatnonzero(np.asarray(reach) > reach_thresh):
        best = max(best, float(np.mean(pocket[i:i + win])))
    return best


def process_clip(path, cfg: Config, vis_path=None, max_frames=None, start_frame=0, end_frame=None):
    """Returns (features, timing, series).

    features: clip-level summaries; timing: ms per frame per stage and FPS;
    series: per-frame reach and pocket values, kept so --fit can re-tune
    thresholds without re-reading the video."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open {path}")
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if start_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    seg_len = None if end_frame is None else end_frame - start_frame + 1  # end is inclusive

    fg = Foreground(cfg)
    hog = HOGPeople(cfg)
    t = {"preprocess": 0.0, "bgsub": 0.0, "edges": 0.0, "hog": 0.0, "zones": 0.0}

    writer = None
    prev = None
    first_edges = None
    last_edges = last_mask = None
    box, box_src = None, "none"
    hog_box, hog_age, prev_cx = None, 999, None
    rows = []
    hog_box, hog_age, prev_cx = None, 999, None
    n = 0
    t_start = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and n >= max_frames) or (seg_len and n >= seg_len):
            break
        t0 = time.perf_counter()
        frame, gray, blurred = preprocess(frame, cfg)
        t1 = time.perf_counter()
        mask = fg.apply(blurred)
        t2 = time.perf_counter()
        edge = edges(blurred, cfg)
        t3 = time.perf_counter()

        hog_hit = False
        if n % cfg.hog_every_n == 0:
            dets = hog.detect(frame)
            if dets:
                hog_box, hog_age, hog_hit = dets[0][0], 0, True
        hog_age += 1
        blob = fg.largest_blob(mask)
        if hog_box is not None and hog_age <= cfg.hog_every_n:
            box, box_src = hog_box, "hog"
        elif blob:
            box, box_src = fg.core_body(mask, blob), "blob"
        else:
            box, box_src = None, "none"
        t4 = time.perf_counter()

        reach = pocket = 0.0
        standing = False
        if box is not None:
            cx = box[0] + box[2] / 2
            if prev_cx is not None:
                standing = abs(cx - prev_cx) / max(1, box[3]) < cfg.max_speed
            prev_cx = cx
        else:
            prev_cx = None
        # Only score frames where the person stands still: picking and hiding happen
        # while standing, and walking makes the whole body look like "motion".
        if standing and prev is not None:
            motion = motion_mask(prev, blurred, cfg)
            reach_z, pocket_z = zones(box, frame.shape, cfg)
            # reach: foreground beside the body = arm out to a shelf
            reach = max((_frac(mask, z) for z in reach_z), default=0.0)
            # pocket: frame-to-frame motion at the waist = hand moving to pocket / bag
            pocket = _frac(motion, pocket_z)
        t5 = time.perf_counter()

        if n == 5:  # skip the first frames while MOG2 warms up
            first_edges = edge.copy()
        last_edges, last_mask = edge, mask
        prev = blurred
        rows.append((box is not None, hog_hit, reach, pocket,
                     float(np.count_nonzero(mask)) / mask.size))

        t["preprocess"] += t1 - t0
        t["bgsub"] += t2 - t1
        t["edges"] += t3 - t2
        t["hog"] += t4 - t3
        t["zones"] += t5 - t4

        if vis_path:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(vis_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps_src, (w, h))
            writer.write(_draw(frame, mask, box, box_src, reach, pocket, cfg))
        n += 1

    total = time.perf_counter() - t_start
    cap.release()
    if writer:
        writer.release()
    if n == 0:
        raise IOError(f"no frames read from {path}")

    arr = np.array(rows, dtype=float)
    present, hog_hits, reach, pocket, fgr = arr.T

    pocket_after = pocket_after_reach(reach, pocket, fps_src,
                                      cfg.rules["reach_thresh"], cfg.conceal_window_s)

    # shelf change: edges that differ between start and end, outside the person mask
    scene_change = 0.0
    if first_edges is not None:
        bg = last_mask == 0
        diff = cv2.bitwise_xor(first_edges, last_edges)
        scene_change = float(np.count_nonzero(diff[bg])) / max(1, np.count_nonzero(bg))

    hog_frames = max(1, (n + cfg.hog_every_n - 1) // cfg.hog_every_n)
    feats = {
        "frames": n,
        "person_frac": float(present.mean()),
        "hog_frac": float(hog_hits.sum() / hog_frames),
        "fg_mean": float(fgr.mean()),
        "reach_p95": float(np.percentile(reach, 95)),
        "reach_seconds": float((reach > cfg.rules["reach_thresh"]).sum() / fps_src),
        "pocket_p95": float(np.percentile(pocket, 95)),
        "pocket_after_reach": pocket_after,
        "scene_edge_change": scene_change,
    }
    series = {"reach": reach, "pocket": pocket, "fps": fps_src}
    timing = {k: v / n * 1000 for k, v in t.items()}  # ms per frame
    timing["fps"] = n / total
    return feats, timing, series


def _draw(frame, mask, box, src, reach, pocket, cfg):
    out = frame.copy()
    out[mask > 0] = (0.6 * out[mask > 0] + 0.4 * np.array([0, 0, 255])).astype(np.uint8)
    if box is not None:
        x, y, w, h = box
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0) if src == "hog" else (0, 200, 255), 2)
        reach_z, pocket_z = zones(box, frame.shape, cfg)
        for z in reach_z:
            cv2.rectangle(out, z[:2], z[2:], (255, 0, 0), 1)
        if pocket_z:
            cv2.rectangle(out, pocket_z[:2], pocket_z[2:], (255, 0, 255), 1)
    cv2.putText(out, f"reach {reach:.2f}  pocket {pocket:.2f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return out
