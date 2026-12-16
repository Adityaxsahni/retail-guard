"""The three classical building blocks: filtering + background subtraction,
edge detection, and the HOG + linear SVM people detector."""
import cv2
import numpy as np

from .config import Config


def preprocess(frame, cfg: Config):
    """Resize, convert to grey and Gaussian-blur one BGR frame. (CV Unit 3)"""
    h, w = frame.shape[:2]
    if w != cfg.resize_width:
        scale = cfg.resize_width / w
        frame = cv2.resize(frame, (cfg.resize_width, int(round(h * scale))),
                           interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    k = cfg.blur_ksize | 1  # kernel must be odd
    blurred = cv2.GaussianBlur(gray, (k, k), 0)
    return frame, gray, blurred


class Foreground:
    """MOG2 background subtraction followed by morphological clean-up. (CV Unit 3)"""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.mog = cv2.createBackgroundSubtractorMOG2(
            history=cfg.mog2_history,
            varThreshold=cfg.mog2_var_threshold,
            detectShadows=cfg.mog2_detect_shadows)
        k = cfg.morph_ksize
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    def apply(self, blurred):
        raw = self.mog.apply(blurred, learningRate=self.cfg.mog2_learning_rate)
        # 255 = foreground, 127 = shadow. Drop shadows with a binary threshold.
        _, mask = cv2.threshold(raw, 200, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)   # remove specks
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)  # fill holes
        return mask

    def largest_blob(self, mask):
        """Box (x, y, w, h) around the largest foreground blob, or None.

        A body is often split into pieces (head, torso, legs) where clothes match
        the shelf behind, so pieces that sit above or below the largest blob
        (overlapping it in x by half their width) are merged into its box."""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) < self.cfg.min_blob_area * mask.size:
            return None
        x, y, w, h = cv2.boundingRect(c)
        x1, y1, x2, y2 = x, y, x + w, y + h
        for o in contours:
            if cv2.contourArea(o) < 0.05 * cv2.contourArea(c):
                continue
            ox, oy, ow, oh = cv2.boundingRect(o)
            overlap = min(x + w, ox + ow) - max(x, ox)
            if overlap > 0.5 * ow:
                x1, y1 = min(x1, ox), min(y1, oy)
                x2, y2 = max(x2, ox + ow), max(y2, oy + oh)
        return (x1, y1, x2 - x1, y2 - y1)

    @staticmethod
    def core_body(mask, box, frac=0.4):
        """Shrink a blob box to the torso using the column projection profile:
        keep columns whose foreground count is >= frac x the busiest column.
        An outstretched arm is thin, so it falls outside the core box."""
        x, y, w, h = box
        cols = np.count_nonzero(mask[y:y + h, x:x + w], axis=0)
        if cols.max() == 0:
            return box
        keep = np.flatnonzero(cols >= frac * cols.max())
        return (x + int(keep[0]), y, int(keep[-1] - keep[0] + 1), h)


def edges(blurred, cfg: Config):
    """Canny edge map. (CV Unit 4)"""
    return cv2.Canny(blurred, cfg.canny_low, cfg.canny_high)


def motion_mask(prev_blurred, blurred, cfg: Config):
    """Frame differencing: pixels that changed since the last frame."""
    diff = cv2.absdiff(prev_blurred, blurred)
    _, m = cv2.threshold(diff, cfg.diff_threshold, 255, cv2.THRESH_BINARY)
    return m


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def nms(boxes, scores, iou_thresh):
    """Plain non-maximum suppression; returns kept (box, score) pairs."""
    order = np.argsort(scores)[::-1]
    keep = []
    for i in order:
        if all(_iou(boxes[i], boxes[j]) < iou_thresh for j in keep):
            keep.append(i)
    return [(tuple(int(v) for v in boxes[i]), float(scores[i])) for i in keep]


class HOGPeople:
    """Dalal-Triggs HOG features + OpenCV's pre-trained linear SVM. (CV Units 4-5)"""

    def __init__(self, cfg: Config):
        if not hasattr(cv2, "HOGDescriptor"):
            raise RuntimeError("cv2.HOGDescriptor missing: install opencv-python 4.x "
                               "(OpenCV 5 moved HOG out of the main package)")
        self.cfg = cfg
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame_bgr):
        s = self.cfg.hog_win_stride
        boxes, weights = self.hog.detectMultiScale(
            frame_bgr, winStride=(s, s), padding=(8, 8), scale=self.cfg.hog_scale)
        if len(boxes) == 0:
            return []
        weights = np.asarray(weights).reshape(-1)
        good = weights >= self.cfg.hog_min_score
        if not good.any():
            return []
        return nms(np.asarray(boxes)[good], weights[good], self.cfg.nms_iou)
