"""Checks for Step 5 (no video, no MediaPipe needed).

    python -m pytest tests/test_action.py -q
    python tests/test_action.py
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cv.action.config import FIRST_KEPT, K, KP_NAMES, N_KP, ActionConfig  # noqa: E402
from cv.action.dataset import clip_scores, clip_timeline, decide, load_cache, split_windows  # noqa: E402
from cv.action.features import BASE_NAMES, add_speed, flip, frame_features, windows  # noqa: E402
from cv.action.make_synthetic import REST  # noqa: E402
from cv.action.models import StatsModel  # noqa: E402

CFG = ActionConfig()


def skeleton(hip=(300.0, 200.0), h=200.0, wrist_r=(0.11, -0.02)):
    k = np.zeros((N_KP, 3), np.float32)
    for name, (x, y) in REST.items():
        k[K[name]] = [hip[0] + x * h, hip[1] + y * h, 0.9]
    for n in ("pinky", "index", "thumb"):
        k[K[f"l_{n}"]] = k[K["l_wrist"]]
        k[K[f"r_{n}"]] = k[K["r_wrist"]]
    k[K["r_wrist"], :2] = [hip[0] + wrist_r[0] * h, hip[1] + wrist_r[1] * h]
    box = np.array([hip[0] - 0.18 * h, hip[1] - 0.55 * h, hip[0] + 0.18 * h, hip[1] + 0.45 * h], np.float32)
    return k, box


NOBAG = np.full(4, np.nan, np.float32)


def test_no_face_points():
    assert FIRST_KEPT == 11 and N_KP == 22
    assert not any(w in n for n in KP_NAMES for w in ("nose", "eye", "ear", "mouth"))


def test_position_and_size_do_not_matter():
    k1, b1 = skeleton((300, 200), 200)
    k2, b2 = skeleton((90, 330), 90)            # other place in the frame, further from the camera
    f1, f2 = frame_features(k1, b1, NOBAG, 0, CFG), frame_features(k2, b2, NOBAG, 0, CFG)
    assert np.allclose(f1, f2, atol=1e-4)


def test_hand_at_pocket_is_close_to_hip():
    i = BASE_NAMES.index("r_wrist_hip")
    rest = frame_features(*skeleton(), NOBAG, 0, CFG)[i]
    pocket = frame_features(*skeleton(wrist_r=(0.06, 0.02)), NOBAG, 0, CFG)[i]
    shelf = frame_features(*skeleton(wrist_r=(0.38, -0.35)), NOBAG, 0, CFG)[i]
    assert pocket < rest < shelf


def test_missing_pose_gives_flag_not_crash():
    k = np.full((N_KP, 3), np.nan, np.float32)
    f = frame_features(k, skeleton()[1], NOBAG, 1, CFG)
    assert np.isfinite(f).all() and f[BASE_NAMES.index("pose_ok")] == 0


def test_mirror_swaps_hands():
    seq = add_speed(np.stack([frame_features(*skeleton(wrist_r=(0.11 + 0.02 * t, -0.02)), NOBAG, 1, CFG)
                              for t in range(10)]))
    assert np.allclose(flip(flip(seq)), seq)
    m = flip(seq)
    assert np.allclose(m[:, BASE_NAMES.index("l_wrist_hip")], seq[:, BASE_NAMES.index("r_wrist_hip")])
    assert np.allclose(m[:, BASE_NAMES.index("l_wrist_dx")], -seq[:, BASE_NAMES.index("r_wrist_dx")])


def test_windows():
    W = int(round(CFG.window_s * CFG.pose_fps))
    X, ends = windows(np.zeros((12, 5)), CFG)          # shorter than one window: padded
    assert X.shape == (1, W, 5) and ends.tolist() == [11]
    X, ends = windows(np.zeros((W + 7, 5)), CFG)
    assert X.shape[1] == W and ends[-1] == W + 6


def test_synthetic_end_to_end():
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([sys.executable, "-m", "cv.action.make_synthetic", "--out", d, "--clips", "10"],
                       cwd=ROOT, check=True, capture_output=True)
        clips = load_cache(d, CFG)
        assert len(clips) == 30 and all(c["actor"] == 1 for c in clips)
        X, y = split_windows(clips, "train", CFG)
        assert X.ndim == 3 and set(y.tolist()) == {0, 1, 2}
        m = StatsModel().fit(X, y)
        preds = [decide(clip_scores(clip_timeline(c, m, CFG)), CFG.clip_rules) for c in clips]
        assert set(preds) <= {"normal", "pick", "conceal"}
        train_acc = np.mean([p == c["label"] for p, c in zip(preds, clips) if c["split"] == "train"])
        assert train_acc > 0.6


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
