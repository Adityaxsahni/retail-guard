"""COCO-17 skeleton (what YOLOv8-pose outputs) and the normalisation used by
every keypoint model here (ST-GCN, LSTM, random forest, rules)."""
import numpy as np

NAMES = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
         "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
V = 17
EDGES = [(0, 1), (0, 2), (1, 3), (2, 4), (0, 5), (0, 6), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
         (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
CENTER = 0          # graph centre for ST-GCN's spatial partition (as in mmskeleton's COCO layout)
HEAD = [0, 1, 2, 3, 4]
FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
L_WR, R_WR, L_HIP, R_HIP, L_SH, R_SH = 9, 10, 11, 12, 5, 6
CLASSES = ["NORMAL", "CONCEALMENT", "DAMAGE"]


def normalize(seq, min_conf=0.05):
    """seq: (T, 17, 3) pixel x, y, confidence -> (T, 17, 3) body-relative.

    Each frame is centred on the hip midpoint (removes walking); the whole window
    is scaled by its median torso length (shoulder-hip), so person size and
    distance to the camera do not matter. Missing joints (conf < min_conf) are 0.
    """
    seq = np.asarray(seq, dtype=np.float32).copy()
    ok = seq[..., 2] >= min_conf
    hips = seq[:, [L_HIP, R_HIP], :2]
    hip_ok = ok[:, [L_HIP, R_HIP]]
    centre = np.zeros((len(seq), 2), np.float32)
    for t in range(len(seq)):
        if hip_ok[t].any():
            centre[t] = hips[t][hip_ok[t]].mean(0)
        elif ok[t].any():
            centre[t] = seq[t, ok[t], :2].mean(0)
        elif t:
            centre[t] = centre[t - 1]
    sh = seq[:, [L_SH, R_SH], :2].mean(1)
    torso = np.linalg.norm(sh - hips.mean(1), axis=1)
    good = ok[:, [L_SH, R_SH, L_HIP, R_HIP]].all(1)
    scale = float(np.median(torso[good])) if good.any() else 1.0
    scale = scale if scale > 1e-3 else 1.0
    seq[..., :2] = (seq[..., :2] - centre[:, None, :]) / scale
    seq[~ok] = 0.0
    return seq


def to_model_input(windows):
    """list/array of normalised (T, V, 3) -> torch-style (N, C=3, T, V, M=1) float32."""
    x = np.asarray(windows, dtype=np.float32)
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2)[..., None])
