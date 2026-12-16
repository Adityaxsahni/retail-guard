"""YOLOv8 detection + ByteTrack tracking, frame by frame.

Persons get a temporary track ID that lives only while the video runs. No face
crop, face embedding or appearance feature is computed or stored: ByteTrack
links boxes across frames by position and motion (Kalman filter + IoU) only.
"""
import time

import numpy as np

from .config import NAME_MAP, DeepConfig


def _load_tracker_args(name, fps, buffer_s):
    from ultralytics.utils import IterableSimpleNamespace, YAML
    from ultralytics.utils.checks import check_yaml
    args = YAML.load(check_yaml(name))
    # track_buffer is in frames at 30 fps in Ultralytics; scale to seconds at this video's fps
    args["track_buffer"] = max(1, int(round(buffer_s * 30)))
    return IterableSimpleNamespace(**args)


def _new_tracker(args, fps):
    from ultralytics.trackers.byte_tracker import BYTETracker
    try:  # Ultralytics < 8.4 takes frame_rate and scales track_buffer by fps / 30
        return BYTETracker(args, frame_rate=int(round(fps)))
    except TypeError:
        args.track_buffer = max(1, int(round(args.track_buffer * fps / 30)))
        return BYTETracker(args)


class Detector:
    def __init__(self, cfg: DeepConfig, model=None):
        from ultralytics import YOLO
        self.cfg = cfg
        self.model = model or YOLO(cfg.weights)
        names = self.model.names  # {id: name}
        self.names = {int(i): str(n) for i, n in names.items()}
        self.cls_of = {}          # model class id -> "person" | "product" | "bag"
        for i, n in names.items():
            for ours, keys in NAME_MAP.items():
                if n.lower() in keys:
                    self.cls_of[int(i)] = ours
        if "person" not in self.cls_of.values():
            print("  ! this model has no person class; persons will not be tracked")
        if "product" not in self.cls_of.values():
            print("  ! this model has no product-like class; picks cannot be detected")
        self.keep = sorted(self.cls_of)
        self.reset(25.0)

    def reset(self, fps):
        """Call at the start of every clip: track IDs start again at 1."""
        args = _load_tracker_args(self.cfg.tracker, fps, self.cfg.track_buffer_s)
        self.trackers = {"person": _new_tracker(args, fps), "product": _new_tracker(args, fps)}
        # product track id -> model class name, e.g. "product" (fine-tuned model) or
        # "bottle" (stock COCO). Step 6 stores it as the item's camera label.
        self.product_label = {}

    def step(self, frame):
        """Returns ({"person": rows, "product": rows, "bag": rows}, timing_ms).
        person/product rows: [x1, y1, x2, y2, track_id, conf]; bag rows: [x1, y1, x2, y2, -1, conf]."""
        c = self.cfg
        t0 = time.perf_counter()
        kw = {"half": True} if c.half else {}  # newer Ultralytics warns about 'half' even when False
        res = self.model.predict(frame, imgsz=c.imgsz, conf=c.conf, iou=c.iou, device=c.device or None,
                                 max_det=c.max_det, classes=self.keep, verbose=False, **kw)[0]
        boxes = res.boxes.cpu().numpy()
        t1 = time.perf_counter()
        ours = np.array([self.cls_of.get(int(k), "") for k in boxes.cls]) if len(boxes) else np.array([])
        out = {}
        for name in ("person", "product"):
            sel = boxes[ours == name] if len(boxes) else boxes
            tr = self.trackers[name].update(sel, frame)
            if name == "product" and len(tr):
                for r in np.asarray(tr):   # ByteTrack rows: x1 y1 x2 y2 id score cls idx
                    self.product_label[int(r[4])] = self.names.get(int(r[6]), "product")
            out[name] = (np.asarray(tr)[:, [0, 1, 2, 3, 4, 5]].astype(float)
                         if len(tr) else np.zeros((0, 6)))
        if len(boxes) and (ours == "bag").any():
            b = boxes[ours == "bag"]
            out["bag"] = np.column_stack([b.xyxy, -np.ones(len(b)), b.conf]).astype(float)
        else:
            out["bag"] = np.zeros((0, 6))
        t2 = time.perf_counter()
        return out, {"detect": 1000 * (t1 - t0), "track": 1000 * (t2 - t1)}
