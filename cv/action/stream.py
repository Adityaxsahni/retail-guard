"""Frame by frame: Step 4 detector + tracker + interaction logic, then MediaPipe
keypoints for every tracked person, about `pose_fps` times a second.

Used by extract.py (labelled clips -> keypoint cache) and live.py (one video
or a webcam -> live pick / conceal / normal per customer).
"""
import time

import numpy as np

from cv.deep.interactions import InteractionTracker, _ioa
from .config import N_KP, ActionConfig
from .pose import PoseEstimator


def nearest_bag(pbox, bags, margin=0.15):
    """The bag box touching this person (grown box), closest to their centre, or NaN."""
    m = margin * (pbox[2] - pbox[0])
    g = (pbox[0] - m, pbox[1], pbox[2] + m, pbox[3])
    c = np.array([(pbox[0] + pbox[2]) / 2, (pbox[1] + pbox[3]) / 2])
    best, bd = None, None
    for b in bags:
        if _ioa(b[:4], g) <= 0.0:
            continue
        d = np.linalg.norm(np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]) - c)
        if bd is None or d < bd:
            best, bd = b[:4], d
    return np.array(best, np.float32) if best is not None else np.full(4, np.nan, np.float32)


class PoseStream:
    def __init__(self, cfg: ActionConfig, deep_cfg, detector, pose: PoseEstimator):
        self.cfg, self.deep_cfg, self.det, self.pose = cfg, deep_cfg, detector, pose

    def reset(self, fps):
        self.fps = fps
        self.det.reset(fps)
        self.it = InteractionTracker(self.deep_cfg, fps)
        self.n, self.last_step = 0, -1
        self.t = {"detect": 0.0, "track": 0.0, "logic": 0.0, "pose": 0.0}

    def step(self, frame):
        """Returns (tracks, rows). rows is empty on frames between pose steps;
        otherwise one dict per tracked person: step, tid, kps (22, 3), box, bag, held."""
        tracks, tm = self.det.step(frame)
        self.t["detect"] += tm["detect"]
        self.t["track"] += tm["track"]
        a = time.perf_counter()
        it = self.it
        it.update(tracks)
        self.t["logic"] += 1000 * (time.perf_counter() - a)
        rows = []
        step = int(round(self.n / self.fps * self.cfg.pose_fps))
        if step != self.last_step:
            self.last_step = step
            a = time.perf_counter()
            holders = {st["holder"] for st in it.products.values()
                       if st.get("last_f") == it.f and st.get("holder") is not None}
            for p in tracks["person"]:
                pid = int(p[4])
                kps = self.pose(frame, p[:4])
                rows.append({"step": step, "tid": pid,
                             "kps": kps if kps is not None else np.full((N_KP, 3), np.nan, np.float32),
                             "box": np.asarray(p[:4], np.float32), "bag": nearest_bag(p[:4], tracks["bag"]),
                             "held": int(pid in holders)})
            self.t["pose"] += 1000 * (time.perf_counter() - a)
        self.n += 1
        return tracks, rows

    def timing(self):
        return {k: v / max(self.n, 1) for k, v in self.t.items()}


def rows_to_arrays(rows):
    if not rows:
        return {"step": np.zeros(0, np.int32), "tid": np.zeros(0, np.int32),
                "kps": np.zeros((0, N_KP, 3), np.float32), "box": np.zeros((0, 4), np.float32),
                "bag": np.zeros((0, 4), np.float32), "held": np.zeros(0, np.int8)}
    return {"step": np.array([r["step"] for r in rows], np.int32),
            "tid": np.array([r["tid"] for r in rows], np.int32),
            "kps": np.stack([r["kps"] for r in rows]).astype(np.float32),
            "box": np.stack([r["box"] for r in rows]).astype(np.float32),
            "bag": np.stack([r["bag"] for r in rows]).astype(np.float32),
            "held": np.array([r["held"] for r in rows], np.int8)}
