"""Edge pipeline: ST-GCN shapes, 10 s ring buffer, head blur, detector on scripted actors."""
from pathlib import Path

import numpy as np
import pytest
import torch

from edge.skeleton import normalize, to_model_input
from edge.stgcn import STGCN, LSTMBaseline, spatial_adjacency
from edge.synth import dataset

ROOT = Path(__file__).resolve().parents[1]


def test_stgcn_forward_and_graph():
    A = spatial_adjacency()
    assert A.shape == (3, 17, 17)
    assert np.allclose(A.sum(0).sum(0), 1.0, atol=1e-5)          # columns normalised
    X, y, _ = dataset(4, seed=0)
    x = torch.tensor(to_model_input([normalize(s) for s in X]))
    assert x.shape == (12, 3, 30, 17, 1)
    for M in (STGCN, LSTMBaseline):
        out = M().eval()(x)
        assert out.shape == (12, 3)


def test_normalize_is_position_and_scale_invariant():
    X, _, _ = dataset(1, seed=5)
    s = X[0]
    moved = s.copy()
    moved[..., :2] = moved[..., :2] * 1.7 + 55
    moved[s[..., 2] == 0] = 0
    assert np.allclose(normalize(s), normalize(moved), atol=1e-4)


def test_ring_buffer_makes_10s_clip():
    from edge.ring_buffer import ClipRecorder, RingBuffer
    ring = RingBuffer(5.0)
    frames = [np.full((120, 160, 3), i % 255, np.uint8) for i in range(15 * 12)]
    t0 = 1000.0
    rec = None
    for i, f in enumerate(frames):
        ts = t0 + i / 15
        ring.push(ts, f)
        if rec:
            rec.feed(ts, f)
            if rec.done(ts):
                break
        if rec is None and ts >= t0 + 6.0:
            rec = ClipRecorder({"event_ts": ts}, ring, 5.0, 5.0)
    assert len(ring) <= 5 * 15 + 2
    data, meta = rec.encode()
    assert len(data) > 1000 and meta["mime_type"] in ("video/mp4", "video/webm")
    assert 9.8 <= meta["duration_s"] <= 10.3
    assert abs(meta["pre_event_s"] - 5.0) < 0.1 and abs(meta["post_event_s"] - 5.0) < 0.1


def test_blur_heads_only_touches_heads():
    from edge.pose import Person
    from edge.ring_buffer import blur_heads
    img = (np.random.default_rng(0).integers(0, 255, (200, 200, 3))).astype(np.uint8)
    k = np.zeros((17, 3), np.float32)
    k[:5, :2] = [[100, 40], [95, 36], [105, 36], [90, 40], [110, 40]]
    k[:5, 2] = 0.9
    k[5:7, :2] = [[85, 60], [115, 60]]
    k[5:7, 2] = 0.9
    out = blur_heads(img.copy(), [Person(1, k, np.array([80, 25, 120, 190], np.float32))])
    head = np.abs(out[30:50, 90:110].astype(int) - img[30:50, 90:110]).mean()
    feet = np.abs(out[150:200].astype(int) - img[150:200]).mean()
    assert head > 20 and feet == 0


@pytest.mark.skipif(not (ROOT / "models" / "stgcn_sim.pt").is_file(), reason="run python -m edge.train first")
def test_detector_on_scripted_actors():
    from edge.detector import BehaviorDetector
    from edge.sim import SimCamera, SimDirector
    cam = SimCamera("CAM-T", "electronics", seed=1)
    d = SimDirector([cam], seed=3, ambient=False)
    t0 = 10_000.0
    conceal = d.scenario("conceal", "C-1", "electronics", start=t0)
    normal = d.scenario("normal", "C-2", "electronics", start=t0 + 40)
    det = BehaviorDetector(ROOT / "models" / "stgcn_sim.pt", cooldown_s=30)     # simulated actors -> sim model
    events = []
    for i in range(int(80 * 15)):
        now = t0 + i / 15
        _, people = cam.frame(now)
        events += det.update(now, people)
    got = {(e["track_id"], e["behavior_type"]) for e in events}
    assert (conceal["track_id"], "CONCEALMENT") in got
    assert not any(t == normal["track_id"] for t, _ in got)
