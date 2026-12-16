"""Per-person behaviour detector: keypoint history -> ST-GCN -> confident, de-duplicated events.

For every track id it keeps ~2.5 s of keypoints with their timestamps and,
every `stride_s`, resamples the last 2 s to exactly 30 frames at 15 fps
(so a 10 fps or 25 fps camera feeds the model the same way), normalises and
classifies. An event fires only when:
  * the behaviour's probability is over its threshold in k of the last n
    windows (default 2 of 3), so a single odd window does not alert; and
  * that track has had no alert for the same behaviour in the last
    `cooldown_s` seconds (one incident per act, not one per window).
Thresholds, cooldown and window come from the Store Configuration page via
the heartbeat (apply_settings).
"""
import time
import uuid
from collections import defaultdict, deque

import numpy as np

from .skeleton import CLASSES, normalize, to_model_input


def load_model(path):
    """-> (callable numpy (N, 3, T, V, 1) -> logits, meta). .npz = NumPy ST-GCN (no PyTorch), else PyTorch."""
    if str(path).endswith(".npz"):
        from .stgcn_np import load
        return load(path)
    import torch

    from .stgcn import load
    model, meta = load(path)

    def run(x):
        with torch.no_grad():
            return model(torch.tensor(x)).numpy()
    return run, meta


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class BehaviorDetector:
    def __init__(self, model_path, fps=15, window=30, stride_s=0.4, k=2, n=3, thresholds=None, cooldown_s=30.0,
                 min_visible=0.5, min_height_px=110, min_arm_conf=0.45):
        self.model, self.meta = load_model(model_path)
        self.model_name = f"st-gcn ({self.meta.get('trained_on', '?')[:40]})"
        self.fps, self.window, self.stride_s, self.k, self.n = fps, window, stride_s, k, n
        self.thresholds = {"CONCEALMENT": 0.70, "DAMAGE": 0.75, **(thresholds or {})}
        self.cooldown_s, self.min_visible = cooldown_s, min_visible
        # people smaller than this (box height) or with unsure arm/hip joints are not
        # classified: their keypoints are too noisy (GUESS: 110 px, 0.45; tune on real clips)
        self.min_height_px, self.min_arm_conf = min_height_px, min_arm_conf
        self.hist = defaultdict(lambda: deque(maxlen=200))        # track -> (ts, kpts)
        self.recent = defaultdict(lambda: deque(maxlen=n))         # track -> recent prob vectors
        self.last_run = defaultdict(float)
        self.last_alert = {}
        self.last_seen = {}
        self.timings = deque(maxlen=100)

    def apply_settings(self, s):
        for b in ("CONCEALMENT", "DAMAGE"):
            if f"threshold.{b}" in s:
                self.thresholds[b] = float(s[f"threshold.{b}"])
        self.cooldown_s = float(s.get("cooldown_s", self.cooldown_s))
        self.window = int(s.get("window_frames", self.window))

    def _resample(self, h, now):
        span = self.window / self.fps
        ts = np.array([t for t, _ in h])
        if ts[-1] - ts[0] < span * 0.8:
            return None
        want = np.linspace(now - span, now, self.window)
        idx = np.clip(np.searchsorted(ts, want), 0, len(ts) - 1)
        prev = np.clip(idx - 1, 0, len(ts) - 1)
        idx = np.where(np.abs(ts[prev] - want) < np.abs(ts[idx] - want), prev, idx)
        return np.stack([h[i][1] for i in idx])

    def update(self, now, people):
        """people: list of edge.pose.Person. -> list of event dicts (not yet sent)."""
        events, batch, tids = [], [], []
        for p in people:
            self.hist[p.track_id].append((now, p.kpts))
            self.last_seen[p.track_id] = now
        for tid in [t for t, s in self.last_seen.items() if now - s > 3.0]:      # forget gone people
            for d in (self.hist, self.recent, self.last_run, self.last_seen):
                d.pop(tid, None)
        for p in people:
            tid = p.track_id
            if now - self.last_run[tid] < self.stride_s:
                continue
            if p.box is not None and (p.box[3] - p.box[1]) < self.min_height_px:
                continue
            if float(np.mean(p.kpts[[5, 6, 7, 8, 9, 10, 11, 12], 2])) < self.min_arm_conf:
                continue
            seq = self._resample(list(self.hist[tid]), now)
            if seq is None or (seq[..., 2] > 0.2).mean() < self.min_visible:
                continue
            self.last_run[tid] = now
            batch.append(normalize(seq))
            tids.append(tid)
        if not batch:
            return events
        t0 = time.perf_counter()
        probs = softmax(self.model(to_model_input(batch)))
        self.timings.append((time.perf_counter() - t0) * 1000 / len(batch))
        for tid, pr in zip(tids, probs):
            self.recent[tid].append(pr)
            hist = np.stack(self.recent[tid])
            for ci, beh in enumerate(CLASSES):
                if ci == 0:
                    continue
                hits = (hist[:, ci] >= self.thresholds[beh]).sum()
                if hits >= min(self.k, self.n) and now - self.last_alert.get((tid, beh), -1e9) >= self.cooldown_s:
                    self.last_alert[(tid, beh)] = now
                    events.append({"event_uid": uuid.uuid4().hex, "behavior_type": beh,
                                   "confidence": round(float(hist[:, ci].max()), 4), "event_ts": now,
                                   "track_id": int(tid), "model_name": self.model_name,
                                   "details": {"window_probs": [[round(float(x), 3) for x in w] for w in hist],
                                               "classes": CLASSES, "threshold": self.thresholds[beh],
                                               "k_of_n": [self.k, self.n]}})
        return events

    def latency_ms(self):
        return round(float(np.mean(self.timings)), 2) if self.timings else None
