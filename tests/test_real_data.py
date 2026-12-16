"""PoseLift loader and real-data evaluation helpers (no dataset download needed)."""
import pickle

import numpy as np
import pytest

from edge import poselift
from edge.train_real import replay_detector, window_metrics


def _write_video(path, n_frames, people):
    """people: {pid: (first, last)} -> PoseLift-style pickle with (y, x, conf) keypoints."""
    d = {}
    for f in range(n_frames):
        d[f] = {}
        for pid, (a, b) in people.items():
            if a <= f <= b:
                k = np.zeros((17, 3), np.float16)
                k[:, 0] = 100 + np.arange(17) * 5          # y
                k[:, 1] = 300 + pid * 50                  # x
                k[:, 2] = 0.9
                d[f][pid] = [[0, 0, 10, 10], k]
    path.write_bytes(pickle.dumps(d))


def test_loader_swaps_yx_and_keeps_labels(tmp_path):
    root = tmp_path / "Pickle_files"
    for s in ("Train", "Test", "GT"):
        (root / s).mkdir(parents=True)
    _write_video(root / "Train" / "1_1.pkl", 40, {1: (0, 39)})
    _write_video(root / "Test" / "1_2.pkl", 40, {1: (0, 39), 2: (10, 39)})
    lab = np.zeros(40, np.int8)
    lab[20:40] = 1
    np.save(root / "GT" / "1_2.npy", lab)
    vids = poselift.load_all(root)
    assert [v.name for v in vids] == ["Train/1_1", "Test/1_2"]
    assert not vids[0].shoplifting and vids[1].shoplifting
    tr = vids[1].tracks[0]
    assert tr.kpts.shape == (40, 17, 3)
    assert np.allclose(tr.kpts[0, :, 0], 350) and np.allclose(tr.kpts[0, :3, 1], [100, 105, 110])   # x, then y
    assert tr.alone[:10].all() and not tr.alone[10:].any()
    ws = poselift.windows(tr, T=30, hop=5)
    assert ws[-1][1] == 1 and ws[0][1] == 0          # last window mostly labelled, first not


def test_short_tracks_are_padded():
    tr = poselift.Track("Test/x", 1, 5, np.ones((20, 17, 3), np.float32), np.ones(20, np.int8), np.ones(20, bool))
    ws = poselift.windows(tr, T=30, hop=5)
    assert len(ws) == 1 and ws[0][0].shape == (30, 17, 3) and ws[0][1] == 1
    tiny = poselift.Track("Test/x", 1, 5, tr.kpts[:10], tr.labels[:10], tr.alone[:10])
    assert poselift.windows(tiny, T=30) == []          # under half a window: skipped


def test_dataset_pickles_cannot_run_code(tmp_path):
    class Evil:
        def __reduce__(self):
            return (print, ("pwned",))
    p = tmp_path / "evil.pkl"
    p.write_bytes(pickle.dumps({0: Evil()}))
    with pytest.raises(pickle.UnpicklingError):
        poselift.safe_load(p)


def test_window_metrics_and_detector_replay():
    y = np.array([0, 0, 0, 1, 1])
    prob = np.array([[.9, .1, 0], [.8, .2, 0], [.2, .8, 0], [.1, .9, 0], [.7, .3, 0]], np.float32)
    m = window_metrics(y, prob, np.ones(5, bool))
    assert m["conceal_recall"] == 0.5 and m["false_alarm_rate"] == pytest.approx(1 / 3, abs=1e-3)

    lab = np.zeros(100, np.int8)
    lab[50:80] = 1
    v = poselift.Video("Test/v", "Test", 100, lab, [])
    ends = np.arange(29, 100, 6)
    p = np.zeros((len(ends), 3), np.float32)
    p[:, 0] = 1
    hit = (ends >= 50) & (ends < 80)
    p[hit, 0], p[hit, 1] = 0.05, 0.95
    te = {"vid": np.zeros(len(ends), int), "pid": np.ones(len(ends), int), "end": ends}
    r = replay_detector([v], te, p, 0.9)
    assert r["caught"] == 1 and r["false_alerts"] == 0
