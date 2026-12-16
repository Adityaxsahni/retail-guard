"""MediaPipe body keypoints for each tracked person.

For every person box from Step 4 (YOLOv8 + ByteTrack) the box is grown a
little, cropped, and given to MediaPipe's Pose Landmarker. Of the 33 points it
returns, the 11 face points (nose, eyes, ears, mouth) are thrown away at once:
only shoulders, arms, hands, hips and legs are kept, in full-frame pixels.
No face crop, face point or image is stored.

Uses the MediaPipe Tasks API (MediaPipe 0.10.x and 1.x). The old
`mp.solutions.pose` API is gone from MediaPipe 1.x.
"""
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from .config import FIRST_KEPT, N_KP, POSE_MODELS, ActionConfig

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"


def model_path(name):
    """Local path of the Pose Landmarker model, downloading it once if missing."""
    if Path(name).suffix == ".task" and Path(name).exists():
        return str(name)
    url = POSE_MODELS[name]
    p = MODEL_DIR / Path(url).name
    if not p.exists():
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, p)
    return str(p)


class PoseEstimator:
    def __init__(self, cfg: ActionConfig):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision
        self.mp, self.cfg = mp, cfg
        opts = vision.PoseLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=model_path(cfg.pose_model)),
            running_mode=vision.RunningMode.IMAGE,   # one crop at a time, any person, any order
            num_poses=1,
            min_pose_detection_confidence=cfg.min_pose_conf,
            min_pose_presence_confidence=cfg.min_pose_conf,
            min_tracking_confidence=cfg.min_pose_conf)
        self.lm = vision.PoseLandmarker.create_from_options(opts)

    def close(self):
        self.lm.close()

    def crop_box(self, box, W, H):
        x1, y1, x2, y2 = box[:4]
        pw, ph = self.cfg.crop_pad * (x2 - x1), self.cfg.crop_pad * (y2 - y1) / 2
        return (int(max(0, x1 - pw)), int(max(0, y1 - ph)), int(min(W, x2 + pw)), int(min(H, y2 + ph)))

    def __call__(self, frame_bgr, box):
        """Returns a (22, 3) array of x, y (full-frame pixels) and visibility for
        one person, or None if the person is too small or no pose was found."""
        H, W = frame_bgr.shape[:2]
        if box[3] - box[1] < self.cfg.min_person_h:
            return None
        cx1, cy1, cx2, cy2 = self.crop_box(box, W, H)
        crop = frame_bgr[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return None
        s = max(1.0, self.cfg.crop_min_h / crop.shape[0])
        if s > 1.0:
            crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
        rgb = np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        res = self.lm.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        if not res.pose_landmarks:
            return None
        pts = res.pose_landmarks[0][FIRST_KEPT:FIRST_KEPT + N_KP]   # face points 0-10 dropped here
        cw, ch = cx2 - cx1, cy2 - cy1
        out = np.array([[cx1 + p.x * cw, cy1 + p.y * ch, p.visibility if p.visibility is not None else 1.0]
                        for p in pts], dtype=np.float32)
        return out
