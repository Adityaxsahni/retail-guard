"""Settings for Step 5: body keypoints (MediaPipe) per tracked person, then an
LSTM or a simple classifier that calls each short window pick / conceal / normal.

Every number marked GUESS was picked by hand, not tuned. `train.py` tunes the
two clip thresholds on the validation clips; the rest stay as set here.
"""
from dataclasses import asdict, dataclass, field

LABELS = ["normal", "pick", "conceal"]

# MediaPipe Pose gives 33 landmarks. 0-10 are on the face (nose, eyes, ears,
# mouth): they are DROPPED the moment MediaPipe returns them and never stored.
# We keep 11-32: shoulders, elbows, wrists, hand points, hips, knees, feet.
FIRST_KEPT = 11
KP_NAMES = ["l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
            "l_pinky", "r_pinky", "l_index", "r_index", "l_thumb", "r_thumb",
            "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle",
            "l_heel", "r_heel", "l_foot", "r_foot"]
K = {n: i for i, n in enumerate(KP_NAMES)}   # name -> index in our 22-point array
N_KP = len(KP_NAMES)
# left <-> right index pairs, for the mirror augmentation
FLIP = [K[n.replace("l_", "r_")] if n.startswith("l_") else K[n.replace("r_", "l_")] for n in KP_NAMES]

POSE_MODELS = {   # MediaPipe Pose Landmarker models (Apache 2.0), downloaded on first use
    "lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "heavy": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
}


@dataclass
class ActionConfig:
    # ---- Keypoints (MediaPipe Pose Landmarker, one crop per tracked person) ----
    pose_model: str = "lite"         # lite | full | heavy (heavier = better on small people, slower)
    pose_fps: float = 15.0           # GUESS: run pose 15 times a second, not on every frame
    crop_pad: float = 0.15           # GUESS: grow the person box 15% each side so arms and bags fit
    crop_min_h: int = 256            # small CCTV people are upscaled to at least this height
    min_pose_conf: float = 0.4       # GUESS: MediaPipe detection / presence confidence
    min_vis: float = 0.3             # GUESS: keypoints less visible than this count as missing
    min_person_h: int = 48           # GUESS: people smaller than this (px) are too far away for pose

    # ---- Sequences ----
    window_s: float = 2.0            # GUESS: one decision looks at 2 s of movement (30 steps at 15 fps)
    stride_s: float = 0.33           # windows start every 1/3 s
    min_track_s: float = 0.7         # GUESS: tracks shorter than this are ignored
    max_gap_s: float = 0.5           # gaps up to this long are filled with the last pose
    use_context: bool = True         # add Step 4 signals (holding a product, bag near the wrist)

    # ---- LSTM ----
    hidden: int = 64
    layers: int = 2
    dropout: float = 0.3
    epochs: int = 60
    batch: int = 64
    lr: float = 2e-3
    patience: int = 12               # stop when val macro F1 has not improved for 12 epochs

    # ---- Clip decision (tuned on the validation clips) ----
    smooth: int = 3                  # average 3 consecutive windows before thresholding
    clip_rules: dict = field(default_factory=lambda: {
        "conceal_p": 0.6,            # GUESS: some window has P(conceal) >= 0.6 -> conceal
        "pick_p": 0.6,               # GUESS: else some window has P(pick) >= 0.6 -> pick
    })

    def to_dict(self):
        return asdict(self)
