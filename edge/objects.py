"""Object detection next to the pose model: products and bags, and who holds them.

The pose model (edge/pose.py) already gives every person a box, a temporary
track id and 17 body keypoints. This module adds the other two things a staff
member wants to see on a camera: the products and the bags.

YoloObjects: YOLOv8 + ByteTrack through cv/deep/detector.py (Step 4), so the
same weights work here:
  * the fine-tuned 3-class model (person / product / bag), or
  * the stock COCO yolov8n.pt, where everyday COCO objects (bottle, cup, phone,
    book, ...) stand in for products and backpack / handbag / suitcase are bags
    (cv/deep/config.py NAME_MAP).
It runs every `every`-th frame (default 3) and repeats its last answer in
between, so a CPU edge box keeps its frame rate.

associate() links each object to a person: a product is `held_by` the person
whose wrist is on or next to it; a bag is `carried_by` the person whose body it
overlaps. Nothing here looks at faces.

scene() packs people + objects into the small JSON that travels with every
live frame (X-Edge-Meta), so the staff app can draw boxes and skeletons on top
of the head-blurred picture.
"""
from dataclasses import dataclass

import numpy as np

LABELS = ("product", "bag")


@dataclass
class Obj:
    label: str                  # "product" | "bag"
    box: np.ndarray             # x1, y1, x2, y2 (pixels)
    score: float = 1.0
    name: str = ""              # model class name, e.g. "bottle" (COCO) or an SKU in the simulator
    track_id: int = -1          # ByteTrack id for products, -1 when untracked
    held_by: int = None         # person track id holding a product
    carried_by: int = None      # person track id carrying a bag


class YoloObjects:
    """YOLOv8 products + bags. `weights`: fine-tuned best.pt or stock yolov8n.pt (COCO)."""

    def __init__(self, weights="yolov8n.pt", imgsz=640, conf=0.25, every=3, fps=15.0, device=""):
        from cv.deep.config import DeepConfig
        from cv.deep.detector import Detector
        self.det = Detector(DeepConfig(weights=weights, imgsz=imgsz, conf=conf, device=device))
        # people come from the pose model: do not detect or track them twice
        self.det.keep = [i for i in self.det.keep if self.det.cls_of[i] != "person"]
        self.det.reset(fps)
        self.every, self.n, self.last = max(1, int(every)), 0, []
        self.conf = conf
        self.name = f"{str(weights).split('/')[-1].replace('.pt', '')} (objects) + ByteTrack"

    def __call__(self, frame):
        self.n += 1
        if (self.n - 1) % self.every:
            return [Obj(o.label, o.box.copy(), o.score, o.name, o.track_id) for o in self.last]
        rows, _ = self.det.step(frame)
        out = []
        for r in rows.get("product", []):
            tid = int(r[4])
            out.append(Obj("product", np.asarray(r[:4], np.float32), float(r[5]),
                           self.det.product_label.get(tid, "product"), tid))
        for r in rows.get("bag", []):
            if float(r[5]) >= self.conf:
                out.append(Obj("bag", np.asarray(r[:4], np.float32), float(r[5]), "bag", -1))
        self.last = out
        return [Obj(o.label, o.box.copy(), o.score, o.name, o.track_id) for o in out]


def _grow(b, f):
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] - w * f, b[1] - h * f, b[2] + w * f, b[3] + h * f], np.float32)


def _inside(pt, b):
    return b[0] <= pt[0] <= b[2] and b[1] <= pt[1] <= b[3]


def associate(objs, people, min_kpt_conf=0.3):
    """Fill Obj.held_by / Obj.carried_by in place. people: edge.pose.Person (track_id >= 0)."""
    for o in objs:
        o.held_by = o.carried_by = None
        c = np.array([(o.box[0] + o.box[2]) / 2, (o.box[1] + o.box[3]) / 2], np.float32)
        best, best_d = None, 1e9
        for p in people:
            if p.track_id < 0:
                continue
            ph = float(p.box[3] - p.box[1]) if p.box is not None else 150.0
            if o.label == "product":
                # a wrist on the product (box grown by half its size), or within 12% of body height of its centre
                zone = _grow(o.box, 0.5)
                for wi in (9, 10):
                    if p.kpts[wi, 2] < min_kpt_conf:
                        continue
                    w = p.kpts[wi, :2]
                    d = float(np.linalg.norm(w - c))
                    if (_inside(w, zone) or d < 0.12 * ph) and d < best_d:
                        best, best_d = p.track_id, d
            elif p.box is not None and _inside(c, _grow(p.box, 0.15)):
                # bag: its centre on the (slightly widened) body, nearest hip wins
                hips = p.kpts[[11, 12], :2].mean(0)
                d = float(np.linalg.norm(hips - c))
                if d < best_d:
                    best, best_d = p.track_id, d
        if o.label == "product":
            o.held_by = best
        else:
            o.carried_by = best
    return objs


def scene(people, objs, w, h, ts=None, kpt_conf=0.3, tags=None):
    """Compact JSON-ready dict for one live frame (coordinates in that frame's pixels, 1 decimal).
    tags: track id -> {"visitor": "V-00012", "watch": bool} from face recognition, when on."""
    r = lambda a: [round(float(x), 1) for x in a]
    out = {"w": int(w), "h": int(h), "people": [], "objects": []}
    if ts is not None:
        out["ts"] = round(float(ts), 3)
    for p in people:
        if p.track_id < 0:
            continue
        k = p.kpts
        out["people"].append({
            "id": int(p.track_id), "score": round(float(p.score), 2),
            "box": r(p.box) if p.box is not None else r([*k[:, :2].min(0), *k[:, :2].max(0)]),
            # 17 COCO keypoints as [x, y] or null when unsure. Head points (0-4) are left out:
            # the head is blurred and the overlay draws no face landmarks.
            "kpts": [None if i < 5 or k[i, 2] < kpt_conf else r(k[i, :2]) for i in range(17)],
        })
        if tags and p.track_id in tags:
            out["people"][-1].update(tags[p.track_id])
    for o in objs:
        d = {"label": o.label, "name": o.name, "box": r(o.box), "score": round(float(o.score), 2)}
        if o.track_id >= 0:
            d["id"] = int(o.track_id)
        if o.held_by is not None:
            d["held_by"] = int(o.held_by)
        if o.carried_by is not None:
            d["carried_by"] = int(o.carried_by)
        out["objects"].append(d)
    return out


def counts(objs):
    return {"products": sum(o.label == "product" for o in objs), "bags": sum(o.label == "bag" for o in objs),
            "held": sum(o.held_by is not None for o in objs)}


# drawing (local preview window / annotated video files; the staff app draws its own overlay)
BONES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
COLORS = {"person": (80, 200, 255), "product": (60, 200, 80), "bag": (200, 120, 40)}   # BGR


def draw(img, sc, boxes=True, skeleton=True):
    """Draw a scene() dict onto a BGR frame (in place) and return it."""
    import cv2
    for p in sc["people"]:
        k = p["kpts"]
        if skeleton:
            for a, b in BONES:
                if k[a] and k[b]:
                    cv2.line(img, tuple(int(v) for v in k[a]), tuple(int(v) for v in k[b]), (255, 255, 255), 2, cv2.LINE_AA)
            for pt in k:
                if pt:
                    cv2.circle(img, tuple(int(v) for v in pt), 3, COLORS["person"], -1, cv2.LINE_AA)
        if boxes:
            x1, y1, x2, y2 = (int(v) for v in p["box"])
            cv2.rectangle(img, (x1, y1), (x2, y2), COLORS["person"], 1, cv2.LINE_AA)
            cv2.putText(img, f"#{p['id']}", (x1 + 2, max(10, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLORS["person"], 1,
                        cv2.LINE_AA)
    if boxes:
        for o in sc["objects"]:
            x1, y1, x2, y2 = (int(v) for v in o["box"])
            col = COLORS.get(o["label"], (200, 200, 200))
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2 if o.get("held_by") is not None else 1, cv2.LINE_AA)
            tag = o["label"] + (f" > #{o['held_by']}" if o.get("held_by") is not None else "") + \
                (f" > #{o['carried_by']}" if o.get("carried_by") is not None else "")
            cv2.putText(img, tag, (x1, min(img.shape[0] - 2, y2 + 11)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1,
                        cv2.LINE_AA)
    return img
