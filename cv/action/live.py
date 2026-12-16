"""Step 5: live pick / conceal / normal for every customer in one video or a webcam.

    python -m cv.action.live --video data/own_clips/hide_bag_cam1_top_20261212_004.mp4
    python -m cv.action.live --video clip.mp4 --model runs/action/lstm.pt \
        --weights runs/detect/drishticart/weights/best.pt --device 0
    python -m cv.action.live --video 0 --show     # webcam, window on screen

Each customer (temporary ByteTrack id) keeps the last 2 s of body keypoints.
Every pose step the classifier looks at that window; after averaging the last
3 answers, the customer is shown as NORMAL, PICK or CONCEAL. The first time a
customer reaches PICK or CONCEAL an event is written. A CONCEAL event is a
SILENT ALERT for staff to look at: it is never an accusation and nothing is
done automatically.

Writes to --out (default results/action_live/<video name>/):
  actions.csv  time, customer id, P(normal), P(pick), P(conceal), label (each pose step)
  events.csv   pick / conceal events from Step 5, plus Step 4's pick / putback /
               conceal track events with the product's camera label
  people.csv   where each customer stood, every pose step (box only, no image):
               Step 6 uses it to link a bill at the counter to a customer id
  carts.json   Step 4's temporary virtual cart per customer
  meta.json    video name, FPS, frame size (Step 6 reads it)
  overlay.mp4  boxes, body skeleton (no face points), labels, heads blurred
"""
import argparse
import csv
import json
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

from cv.deep.config import DeepConfig
from cv.deep.detector import Detector
from cv.deep.pipeline import blur_heads
from .config import K, LABELS
from .features import track_sequences
from .models import load_model
from .pose import PoseEstimator
from .stream import PoseStream, rows_to_arrays

BONES = [("l_shoulder", "r_shoulder"), ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"),
         ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"), ("l_shoulder", "l_hip"), ("r_shoulder", "r_hip"),
         ("l_hip", "r_hip"), ("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("r_hip", "r_knee"),
         ("r_knee", "r_ankle"), ("l_wrist", "l_index"), ("r_wrist", "r_index")]
COLORS = {"normal": (0, 200, 0), "pick": (0, 200, 255), "conceal": (0, 0, 255)}


class LiveClassifier:
    def __init__(self, model, blob, thresholds=None):
        from .config import ActionConfig
        self.model, self.cfg = model, ActionConfig(**blob["cfg"])
        self.rules = thresholds or blob["clip_rules"]
        self.W = int(round(self.cfg.window_s * self.cfg.pose_fps))
        self.buf = defaultdict(lambda: deque(maxlen=self.W + 10))
        self.recent = defaultdict(lambda: deque(maxlen=self.cfg.smooth))
        self.state, self.fired = {}, defaultdict(set)
        self.ms = 0.0

    def update(self, rows):
        """rows: one pose step from PoseStream. Returns [(tid, probs, label, new_event_or_None)]."""
        out = []
        a = time.perf_counter()
        for r in rows:
            self.buf[r["tid"]].append(r)
        seen = {r["tid"] for r in rows}
        for tid in seen:
            seqs = track_sequences(rows_to_arrays(list(self.buf[tid])), self.cfg).get(tid)
            if not seqs:
                continue
            f = seqs[-1][1][-self.W:]
            if len(f) < self.W:
                f = np.concatenate([np.repeat(f[:1], self.W - len(f), 0), f])
            self.recent[tid].append(self.model.predict_proba(f[None])[0])
            p = np.mean(self.recent[tid], 0)
            if p[2] >= self.rules["conceal_p"]:
                lab = "conceal"
            elif p[1] >= self.rules["pick_p"]:
                lab = "pick"
            else:
                lab = "normal"
            new = lab if lab != "normal" and lab not in self.fired[tid] else None
            if new:
                self.fired[tid].add(lab)
            self.state[tid] = (lab, p)
            out.append((tid, p, lab, new))
        for tid in list(self.buf):          # forget people gone for a while
            if tid not in seen and len(self.buf[tid]) and rows and \
                    rows[0]["step"] - self.buf[tid][-1]["step"] > 5 * self.cfg.pose_fps:
                del self.buf[tid]
        self.ms += 1000 * (time.perf_counter() - a)
        return out


def draw(img, tracks, rows, live: LiveClassifier, banner):
    blur_heads(img, tracks["person"], 0.22)
    kp = {r["tid"]: r["kps"] for r in rows}
    for p in tracks["person"]:
        x1, y1, x2, y2, pid = (int(v) for v in p[:5])
        lab, pr = live.state.get(pid, ("normal", None))
        col = COLORS[lab]
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        txt = f"Customer {pid}: {lab.upper()}" + (f" {pr[LABELS.index(lab)]:.2f}" if pr is not None else "")
        cv2.putText(img, txt, (x1, max(12, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 2)
        k = kp.get(pid)
        if k is not None and np.isfinite(k[:, 0]).any():
            for a, b in BONES:
                pa, pb = k[K[a]], k[K[b]]
                if pa[2] >= 0.3 and pb[2] >= 0.3:
                    cv2.line(img, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), (255, 255, 0), 1)
            for w in ("l_wrist", "r_wrist"):
                if k[K[w], 2] >= 0.3:
                    cv2.circle(img, (int(k[K[w], 0]), int(k[K[w], 1])), 4, (255, 0, 255), -1)
    for i, b in enumerate(banner[-2:]):
        cv2.putText(img, b, (10, 24 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="video file, or a webcam index like 0")
    ap.add_argument("--model", default="runs/action/lstm.pt")
    ap.add_argument("--weights", default=None, help="YOLO weights (default yolov8n.pt)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--conceal-p", type=float, default=None, help="override the fitted threshold")
    ap.add_argument("--pick-p", type=float, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--show", action="store_true", help="show the overlay in a window (q to quit)")
    a = ap.parse_args()

    model, blob = load_model(a.model, "cpu")
    rules = dict(blob["clip_rules"])
    if a.conceal_p is not None:
        rules["conceal_p"] = a.conceal_p
    if a.pick_p is not None:
        rules["pick_p"] = a.pick_p
    live = LiveClassifier(model, blob, rules)
    cfg, dcfg = live.cfg, DeepConfig()
    if a.weights:
        dcfg.weights = a.weights
    if a.device is not None:
        dcfg.device = a.device
    src = int(a.video) if a.video.isdigit() else a.video
    out = Path(a.out or f"results/action_live/{Path(str(a.video)).stem}")
    out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {a.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    fps = fps if 1 <= fps <= 120 else 25.0
    stream = PoseStream(cfg, dcfg, Detector(dcfg), PoseEstimator(cfg))
    stream.reset(fps)
    writer, n, banner, events, actions, people = None, 0, [], [], [], []
    t0 = time.perf_counter()
    while not (a.max_frames and n >= a.max_frames):
        ok, frame = cap.read()
        if not ok:
            break
        tracks, rows = stream.step(frame)
        t = round(n / fps, 2)
        for r in rows:
            b = r["box"]
            people.append([n, t, r["tid"]] + [round(float(v), 1) for v in b])
        for tid, p, lab, new in (live.update(rows) if rows else []):
            actions.append([n, t, tid] + [round(float(x), 4) for x in p] + [lab])
            if new:
                events.append({"frame": n, "t": t, "source": "step5", "type": new, "person": tid,
                               "product": "", "label": "", "p": round(float(p[LABELS.index(new)]), 3)})
                if new == "conceal":
                    banner.append(f"SILENT ALERT: customer {tid} possible conceal at {t:.1f}s - staff to check")
                print(f"  t={t:6.2f}s  {new:8s} customer {tid}  p={p[LABELS.index(new)]:.2f}")
        if not a.no_video or a.show:
            vis = draw(frame, tracks, rows, live, banner)
            if not a.no_video:
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(str(out / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                writer.write(vis)
            if a.show:
                cv2.imshow("DrishtiCart Step 5", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        n += 1
    total = time.perf_counter() - t0
    w_, h_ = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if writer:
        writer.release()
    stream.pose.close()
    stream.it.finish()
    for e in stream.it.events:
        events.append({"frame": e["frame"], "t": e["t"], "source": "step4", "type": e["type"],
                       "person": e["person"], "product": e["product"],
                       "label": stream.det.product_label.get(e["product"], "product"), "p": ""})
    events.sort(key=lambda e: e["frame"])

    with open(out / "actions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t", "customer", "p_normal", "p_pick", "p_conceal", "label"])
        w.writerows(actions)
    with open(out / "events.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "t", "source", "type", "person", "product", "label", "p"])
        w.writeheader()
        w.writerows(events)
    with open(out / "people.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t", "customer", "x1", "y1", "x2", "y2"])
        w.writerows(people)
    (out / "meta.json").write_text(json.dumps({"video": str(a.video), "fps": fps, "frames": n,
                                               "width": w_, "height": h_}, indent=2))
    (out / "carts.json").write_text(json.dumps({f"customer_{k}": v for k, v in stream.it.cart.items()}, indent=2))
    tm = stream.timing()
    print(f"{n} frames at {n / total if total else 0:.1f} FPS (detect {tm['detect']:.1f} ms, track {tm['track']:.2f} ms, "
          f"pose {tm['pose']:.1f} ms, classify {live.ms / max(n, 1):.2f} ms per frame)")
    print(f"{len(live.state)} customers, {sum(e['source'] == 'step5' for e in events)} Step 5 events; wrote {out}")


if __name__ == "__main__":
    main()
