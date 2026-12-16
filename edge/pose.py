"""Pose + tracking front end.

YoloPose: YOLOv8-pose (Ultralytics) for person boxes + 17 COCO keypoints in
one pass, with ByteTrack for a temporary track id per person (no face, no
re-identification across visits). Edge-friendly: yolov8n-pose runs on a
laptop CPU or a Jetson; export to ONNX/TensorRT with `yolo export`.

Both front ends return a list of Person(track_id, kpts (17, 3), box).
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Person:
    track_id: int
    kpts: np.ndarray          # (17, 3) x, y, confidence in pixels
    box: np.ndarray = None    # x1, y1, x2, y2
    score: float = 1.0        # detector confidence


class YoloPose:
    name = "yolov8-pose"

    def __init__(self, weights="yolov8n-pose.pt", conf=0.35, blur_conf=0.10, imgsz=960, device=None,
                 tracker="bytetrack.yaml"):
        """conf: people at least this sure are analysed. blur_conf: anything this sure is
        still head-blurred (privacy errs on the side of blurring too much)."""
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.conf, self.blur_conf, self.imgsz, self.device, self.tracker = conf, blur_conf, imgsz, device, tracker
        self.name = f"{weights.split('/')[-1].replace('.pt', '')} + ByteTrack"

    def __call__(self, frame):
        r = self.model.track(frame, persist=True, tracker=self.tracker, conf=self.blur_conf, imgsz=self.imgsz,
                             device=self.device, classes=[0], verbose=False)[0]
        if r.boxes is None or r.keypoints is None or not len(r.boxes):
            return []
        n = len(r.boxes)
        ids = r.boxes.id.int().cpu().numpy() if r.boxes.id is not None else -np.arange(1, n + 1)
        boxes = r.boxes.xyxy.cpu().numpy()
        scores = r.boxes.conf.cpu().numpy()
        kp = r.keypoints.data.cpu().numpy()          # (N, 17, 3)
        # untracked or low-confidence people get a negative id: blurred, never analysed
        return [Person(int(i) if s >= self.conf else -abs(int(i)) - 100000, k.astype(np.float32), b, float(s))
                for i, k, b, s in zip(ids, kp, boxes, scores)]
