"""Settings for the classical baseline.

Every number marked GUESS was picked by hand, not tuned. `evaluate.py --fit`
re-tunes the rule thresholds on the training split; the rest stay as set here.
"""
from dataclasses import dataclass, field, asdict


@dataclass
class Config:
    # ---- Preprocessing (CV Unit 3: filtering) ----
    resize_width: int = 640          # frames are scaled to this width before anything else
    blur_ksize: int = 5              # Gaussian blur kernel, removes sensor noise / JPEG blocks

    # ---- Background subtraction (CV Unit 3: segmentation) ----
    mog2_history: int = 300          # GUESS: about 10 s of history at 30 fps
    mog2_var_threshold: float = 25.0 # GUESS: OpenCV default is 16; higher = fewer noisy pixels
    mog2_learning_rate: float = 0.001 # GUESS: slow, so a customer standing still is not
                                      # absorbed into the background within a few seconds
    mog2_detect_shadows: bool = True # shadows are marked 127 and then dropped
    morph_ksize: int = 5             # opening/closing kernel to clean the mask
    min_blob_area: float = 0.01      # GUESS: blob must cover 1% of the frame to count as a person

    # ---- Frame differencing (motion inside the body) ----
    diff_threshold: int = 25         # GUESS: grey-level change that counts as motion

    # ---- Edges (CV Unit 4) ----
    canny_low: int = 50
    canny_high: int = 150

    # ---- HOG people detector (CV Units 4-5) ----
    hog_every_n: int = 3             # run HOG on every 3rd frame (it is the slowest step)
    hog_win_stride: int = 8
    hog_scale: float = 1.05
    hog_min_score: float = 0.3       # GUESS: SVM score below this is ignored
    nms_iou: float = 0.4

    # ---- Body zones, as fractions of the person box ----
    # reach zone: strips beside the body at shoulder-to-waist height (arm going to a shelf)
    reach_y: tuple = (0.15, 0.60)
    reach_out: float = 0.5           # GUESS: strip extends 0.5 x box width outside the box
    # pocket zone: centre of the body at waist height (pocket, waistband, bag)
    pocket_x: tuple = (0.2, 0.8)
    pocket_y: tuple = (0.40, 0.75)
    max_speed: float = 0.01          # GUESS: body moving < 1% of its height per frame = standing
    conceal_window_s: float = 3.0    # GUESS: conceal must follow a reach within 3 s

    # ---- Clip-level rules (tuned by --fit) ----
    rules: dict = field(default_factory=lambda: {
        "min_person_frac": 0.20,     # GUESS: person in >= 20% of frames, else "normal"
        "reach_thresh": 0.15,        # GUESS: 95th pct of reach-zone foreground fraction
        "conceal_thresh": 0.05,      # GUESS: mean pocket motion in the 3 s after a reach
    })

    def to_dict(self):
        return asdict(self)
