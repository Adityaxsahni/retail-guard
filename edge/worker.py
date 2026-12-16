"""Edge AI worker: one process per edge box, one thread per camera.

    # simulated cameras (no hardware), all five demo cameras:
    python -m edge.worker --sim
    # a webcam / RTSP camera / video file, with YOLOv8-pose:
    python -m edge.worker --camera CAM-1-APPAREL --source 0
    python -m edge.worker --camera CAM-1-APPAREL --source rtsp://user:pass@192.168.1.20/stream1
    python -m edge.worker --camera CAM-1-APPAREL --source data/demo/apparel.mp4 --loop

Per frame:  read -> pose + track (YOLOv8-pose + ByteTrack, or the simulator) ->
            products + bags (YOLOv8 + ByteTrack every 3rd frame, edge/objects.py) and who holds them ->
            blur heads (nothing leaves the box un-blurred) -> 5 s ring buffer ->
            ST-GCN detector -> on event: webhook POST /api/incidents at once (the
            POS hold starts now), keep recording 5 s, encode the 10 s MP4 and PUT it.
Every ~0.12 s a small JPEG goes to POST /api/edge/frames/<camera> (Redis frame
buffer -> live camera grid), with the boxes and body keypoints of that frame in
X-Edge-Meta so the staff app can draw them over the picture. Every 5 s a heartbeat reports FPS / latency and
fetches the store settings (thresholds, buffer lengths, cooldown).

Environment: API_URL (default http://127.0.0.1:8000), EDGE_SECRET, EDGE_NODE.
"""
import argparse
import logging
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .client import EdgeClient
from .detector import BehaviorDetector
from .objects import associate, counts, scene
from .ring_buffer import ClipRecorder, RingBuffer, blur_heads

log = logging.getLogger("edge")
ROOT = Path(__file__).resolve().parents[1]
# PyTorch checkpoint when PyTorch is installed, else the NumPy export (python -m edge.stgcn_np export ...)
# Real cameras: ST-GCN fine-tuned on real CCTV (PoseLift, docs/real-data.md). Simulated cameras: the model trained
# on the simulator's own synthetic actions (the real-data model does not transfer to the cartoon shoppers).
DEFAULT_MODEL = ROOT / "models" / "stgcn.pt"
SIM_MODEL = ROOT / "models" / "stgcn_sim.pt"
try:
    import torch  # noqa: F401
except ImportError:
    DEFAULT_MODEL = ROOT / "models" / "stgcn.npz"
    SIM_MODEL = ROOT / "models" / "stgcn_sim.npz"
VERSION = "2.0.0"


class Sender(threading.Thread):
    """Webhooks and uploads off the camera loop, in order, with retries."""

    def __init__(self, client: EdgeClient):
        super().__init__(daemon=True, name="edge-sender")
        self.client, self.q = client, queue.Queue(maxsize=500)
        self.sent = self.failed = 0

    def put(self, kind, *args):
        try:
            self.q.put_nowait((kind, args))
        except queue.Full:
            log.error("sender queue full: dropping %s", kind)

    def run(self):
        while True:
            kind, args = self.q.get()
            try:
                if kind == "face":                      # (payload, callback with the server's answer)
                    r = self.client.face(args[0])
                    args[1](r.json() if r is not None and r.status_code == 200 else None)
                    self.sent += 1
                    continue
                r = getattr(self.client, kind)(*args) if kind != "cart_event" else self.client.cart_event(**args[0])
                if r is not None and r.status_code >= 400:
                    log.warning("%s -> %s %s", kind, r.status_code, r.text[:200])
                    self.failed += 1
                else:
                    self.sent += 1
                    if kind == "incident":
                        log.info("incident sent: %s", r.json())
            except Exception as e:
                self.failed += 1
                log.error("%s failed: %s", kind, e)
                if kind == "face":
                    args[1](None)                       # let the tracker try this person again later


class CameraWorker(threading.Thread):
    def __init__(self, code, source, detector: BehaviorDetector, sender: Sender, settings, pose=None, sim=None,
                 fps=15.0, push_fps=8.0, loop=False, encode_pool=None, active=None, idle_fps=None, objects=None,
                 faces=None):
        super().__init__(daemon=True, name=f"cam-{code}")
        self.code, self.source, self.det, self.sender = code, source, detector, sender
        self.pose, self.sim, self.fps, self.push_every, self.loop = pose, sim, fps, 1.0 / push_fps, loop
        self.objects = objects                   # edge.objects.YoloObjects (real camera) or None
        self.held = {}                           # track id -> (ts, product name) last time seen holding one
        self.faces = faces                       # edge.faces.FaceTracker, used only while the store has it on
        self.settings = settings
        self.ring = RingBuffer(settings["buffer.pre_s"])
        self.recorders: list[ClipRecorder] = []
        self.pool = encode_pool or ThreadPoolExecutor(2)
        self.stop_flag = threading.Event()
        self.stats = {"fps": 0.0, "latency_ms": None, "people": 0, "products": 0, "bags": 0, "status": "OFFLINE",
                      "events": 0}
        self._last_push = 0.0
        # Event-driven mode (small servers): full rate only while active(ts) is true, else idle_fps
        # snapshots with no classification.
        self.active, self.idle_fps = active, idle_fps

    def frames(self):
        if self.sim is not None:
            nxt = time.time()
            while not self.stop_flag.is_set():
                period = 1.0 / (self.fps if self.active is None or self.active(time.time()) else self.idle_fps)
                now = time.time()
                if now < nxt:
                    time.sleep(nxt - now)
                now = time.time()
                nxt = max(nxt + period, now)
                img, people, objs = self.sim.frame_full(now)
                yield now, img, people, objs
            return
        src = int(self.source) if str(self.source).isdigit() else self.source
        is_file = isinstance(src, str) and Path(src).is_file()
        while not self.stop_flag.is_set():
            cap = cv2.VideoCapture(src)
            if not cap.isOpened():
                log.error("%s: cannot open %s, retrying in 5 s", self.code, self.source)
                self.stats["status"] = "OFFLINE"
                time.sleep(5)
                continue
            vfps = cap.get(cv2.CAP_PROP_FPS) or self.fps
            t_start, n = time.time(), 0
            while not self.stop_flag.is_set():
                ok, img = cap.read()
                if not ok:
                    break
                n += 1
                if is_file:                              # play files in real time
                    due = t_start + n / vfps
                    if due > time.time():
                        time.sleep(due - time.time())
                yield time.time(), img, None, None
            cap.release()
            if is_file and not self.loop:
                return
            time.sleep(1 if is_file else 3)

    def run(self):
        t_prev, ema = None, None
        for ts, img, people, objs in self.frames():
            t0 = time.perf_counter()
            if img.shape[1] > 960:                       # keep the edge cheap
                s = 960 / img.shape[1]
                img = cv2.resize(img, (960, int(img.shape[0] * s)))
                for p in people or []:
                    p.kpts[:, :2] *= s
                    if p.box is not None:
                        p.box = p.box * s
                for o in objs or []:
                    o.box = o.box * s
            if people is None:
                people = self.pose(img)
            if objs is None:
                objs = self.objects(img) if self.objects is not None else []
            if self.faces is not None and self.face_on():
                self.faces.update(ts, img, [p for p in people if p.track_id >= 0])   # before the blur, on the box
            img = blur_heads(img, people)               # everyone, even low-confidence detections
            people = [p for p in people if p.track_id >= 0]
            associate(objs, people)
            for o in objs:
                if o.held_by is not None:
                    self.held[o.held_by] = (ts, o.name or o.label)
            self.ring.push(ts, img)
            for rec in self.recorders:
                rec.feed(ts, img)
            awake = self.active is None or self.active(ts)
            for ev in (self.det.update(ts, people) if awake else []):
                ev.update(camera_code=self.code, pre_event_s=self.settings["buffer.pre_s"],
                          post_event_s=self.settings["buffer.post_s"])
                self._add_scene(ev, ts, people, objs)
                self.sender.put("incident", ev)
                self.recorders.append(ClipRecorder(ev, self.ring, self.settings["buffer.pre_s"],
                                                   self.settings["buffer.post_s"]))
                self.stats["events"] += 1
                log.info("%s: %s on track %s (p=%.2f)", self.code, ev["behavior_type"], ev["track_id"], ev["confidence"])
            for rec in [r for r in self.recorders if r.done(ts)]:
                self.recorders.remove(rec)
                self.pool.submit(self._finish_clip, rec)
            if ts - self._last_push >= (self.push_every if awake else 1.0 / (self.idle_fps or 1.0)):
                self._last_push = ts
                small = img if img.shape[1] <= 640 else cv2.resize(img, (640, int(img.shape[0] * 640 / img.shape[1])))
                ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
                if ok:
                    self.sender.put("frame", self.code, jpg.tobytes(), self._scene_for(small, img, ts, people, objs))
            dt = (time.perf_counter() - t0) * 1000
            if t_prev:
                inst = 1.0 / max(ts - t_prev, 1e-3)
                ema = inst if ema is None else ema * 0.9 + inst * 0.1
            t_prev = ts
            for tid in [t for t, (seen, _) in self.held.items() if ts - seen > 10]:
                self.held.pop(tid, None)
            if self.faces is not None and self.face_on():
                self.stats["face_ms"] = self.faces.latency_ms()
                self.stats["recognised"] = sum(p.track_id in self.faces.result for p in people)
            self.stats.update(fps=round(ema or 0, 1), latency_ms=round(dt, 1), people=len(people), status="ONLINE",
                              **{k: v for k, v in counts(objs).items() if k != "held"},
                              stgcn_ms=self.det.latency_ms(), ring_frames=len(self.ring))
        self.stats["status"] = "OFFLINE"

    def face_on(self):
        s = self.settings
        return bool(int(s.get("face.enabled", 0))) and bool(int(s.get("face.signage_confirmed", 0)))

    def _scene_for(self, small, img, ts, people, objs):
        """Boxes + keypoints in the pushed (possibly smaller) frame's pixels."""
        sc = scene(people, objs, img.shape[1], img.shape[0], ts,
                   tags=self.faces.tags() if self.faces is not None and self.face_on() else None)
        f = small.shape[1] / img.shape[1]
        if f != 1:
            for p in sc["people"]:
                p["box"] = [round(v * f, 1) for v in p["box"]]
                p["kpts"] = [None if k is None else [round(v * f, 1) for v in k] for k in p["kpts"]]
            for o in sc["objects"]:
                o["box"] = [round(v * f, 1) for v in o["box"]]
            sc["w"], sc["h"] = small.shape[1], small.shape[0]
        return sc

    def _add_scene(self, ev, ts, people, objs):
        """What the camera saw with this person at the moment of the event: their box, the products in
        their hands, their bag, and the last product they held (it may already be hidden)."""
        tid = ev["track_id"]
        me = [p for p in people if p.track_id == tid]
        mine = [o for o in objs if tid in (o.held_by, o.carried_by)]
        sc = scene(me, mine, 0, 0)
        last = self.held.get(tid)
        ev["details"]["scene"] = {
            "person_box": sc["people"][0]["box"] if sc["people"] else None,
            "objects": [{k: o[k] for k in ("label", "name", "box", "score") if k in o} | {
                "relation": "held" if "held_by" in o else "carried"} for o in sc["objects"]],
            "last_held": {"name": last[1], "seconds_ago": round(ts - last[0], 1)} if last else None,
        }

    def _finish_clip(self, rec: ClipRecorder):
        try:
            data, meta = rec.encode()
            self.sender.put("clip", rec.event["event_uid"], data, meta)
            log.info("%s: clip %.1f s (%d frames, %d KB) queued", self.code, meta["duration_s"], meta["frame_count"],
                     len(data) // 1024)
        except Exception as e:
            log.exception("clip encode failed: %s", e)


class EdgeNode:
    """Heartbeats, settings, simulator side effects for all cameras of this box."""

    def __init__(self, client: EdgeClient, workers, director=None, sender=None):
        self.client, self.workers, self.director, self.sender = client, workers, director, sender
        self.settings_version = None
        self.stop_flag = threading.Event()

    def heartbeat_loop(self, every=5.0):
        while not self.stop_flag.is_set():
            try:
                import psutil
                sys_stats = {"cpu_pct": psutil.cpu_percent(), "mem_pct": psutil.virtual_memory().percent}
            except Exception:
                sys_stats = {}
            try:
                w0 = self.workers[0] if self.workers else None
                r = self.client.heartbeat({
                    "node": self.client.node, "version": VERSION,
                    "model_info": {"pose": getattr(w0.pose, "name", "simulator (ground-truth keypoints + noise)")
                                   if w0 else None, "action": w0.det.model_name if w0 else None,
                                   "objects": (getattr(w0.objects, "name", None) if w0 and w0.objects is not None
                                               else "simulator (drawn products and bags)" if w0 and w0.sim else None),
                                   "faces": (getattr(w0.faces.engine, "model", None) if w0 and w0.faces is not None
                                             else None),
                                   "trained_on": w0.det.meta.get("trained_on") if w0 else None},
                    "cameras": {w.code: w.stats for w in self.workers},
                    "stats": {**sys_stats, "queue": self.sender.q.qsize() if self.sender else None,
                              "sent": self.sender.sent if self.sender else None,
                              "failed": self.sender.failed if self.sender else None,
                              "stgcn_ms": max((m for m in (w.det.latency_ms() for w in self.workers)
                                                   if m is not None), default=None)}})
                if r.status_code == 200:
                    body = r.json()
                    if body["settings_version"] != self.settings_version:
                        self.settings_version = body["settings_version"]
                        for w in self.workers:
                            w.settings.update(body["settings"])
                            w.det.apply_settings(body["settings"])
                            w.ring.seconds = float(body["settings"]["buffer.pre_s"])
                        log.info("settings applied (version %s)", self.settings_version)
                else:
                    log.warning("heartbeat -> %s %s", r.status_code, r.text[:200])
            except Exception as e:
                log.warning("heartbeat failed: %s", e)
            self.stop_flag.wait(every)

    def director_loop(self):
        kind_to_code = {w.sim.kind: w.code for w in self.workers if w.sim is not None}
        while not self.stop_flag.is_set():
            now = time.time()
            self.director.tick(now)
            for kind, p in self.director.due_side_effects(now):
                if kind == "checkin":
                    self.sender.put("checkin", p["customer_code"], kind_to_code.get(p["camera_kind"]), p["track_id"])
                elif kind == "pick":
                    self.sender.put("cart_event", {"action": "pick", **p})
            self.stop_flag.wait(0.2)

    def start(self):
        for w in self.workers:
            w.start()
        threading.Thread(target=self.heartbeat_loop, daemon=True, name="edge-heartbeat").start()
        if self.director:
            threading.Thread(target=self.director_loop, daemon=True, name="edge-director").start()

    def stop(self):
        self.stop_flag.set()
        for w in self.workers:
            w.stop_flag.set()


SIM_CAMERAS = [("CAM-M-CORRIDOR", "corridor"), ("CAM-G-ENTRY", "entry"), ("CAM-G-GROCERY", "grocery"),
               ("CAM-G-DAIRY", "dairy"), ("CAM-1-APPAREL", "apparel"), ("CAM-1-ELECTRO", "electronics"),
               ("CAM-G-BILLING", "billing")]


def build(api_url, secret, node, sim=True, camera=None, source=None, model=DEFAULT_MODEL, pose_weights=None,
          imgsz=960, loop=False, ambient=True, client=None, settings=None, event_driven=False, idle_fps=1.0, director=None,
          object_weights="yolov8n.pt", object_every=3, face_models=None):
    from server.models import DEFAULT_SETTINGS
    client = client or EdgeClient(api_url, secret, node)
    sender = Sender(client)
    sender.start()
    settings = dict(settings or DEFAULT_SETTINGS)
    pool = ThreadPoolExecutor(2)
    workers = []
    if sim:
        from .sim import SimCamera, SimDirector
        if director is None:
            cams = [SimCamera(code, kind, seed=i) for i, (code, kind) in enumerate(SIM_CAMERAS)]
            director = SimDirector(cams, ambient=ambient)
        cams = list(director.cams.values())
        from .faces import FaceTracker, SimFaces
        sim_faces = SimFaces({c.code: c for c in cams})
        send_face = lambda payload, cb: sender.put("face", payload, cb)
        for c in cams:
            det = BehaviorDetector(model, cooldown_s=settings["cooldown_s"],
                                   thresholds={k.split(".")[1]: v for k, v in settings.items() if k.startswith("threshold.")})
            workers.append(CameraWorker(c.code, f"sim://{c.kind}", det, sender, dict(settings), sim=c,
                                        encode_pool=pool, active=c.busy if event_driven else None,
                                        idle_fps=idle_fps, push_fps=4.0 if event_driven else 8.0,
                                        faces=FaceTracker(sim_faces, send_face, c.code)))
    else:
        from .pose import YoloPose
        pose = YoloPose(pose_weights or "yolov8n-pose.pt", imgsz=imgsz)
        objects = None
        if object_weights:
            from .objects import YoloObjects
            objects = YoloObjects(object_weights, every=object_every)
        faces = None
        try:
            from .faces import MODEL_DIR, FaceEngine, FaceTracker
            faces = FaceTracker(FaceEngine(face_models or MODEL_DIR), lambda payload, cb: sender.put("face", payload, cb),
                                camera)
        except FileNotFoundError as e:
            log.info("face recognition unavailable on this box (%s)", e)
        det = BehaviorDetector(model, cooldown_s=settings["cooldown_s"])
        workers.append(CameraWorker(camera, source, det, sender, dict(settings), pose=pose, loop=loop,
                                    encode_pool=pool, objects=objects, faces=faces))
    return EdgeNode(client, workers, director, sender)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default=os.environ.get("API_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--secret", default=os.environ.get("EDGE_SECRET", "dev-edge-secret-change-me"))
    ap.add_argument("--node", default=os.environ.get("EDGE_NODE", "edge-01"))
    ap.add_argument("--sim", action="store_true", help="simulated cameras (no hardware)")
    ap.add_argument("--camera", help="camera code as configured in the dashboard, e.g. CAM-1-APPAREL")
    ap.add_argument("--source", help="webcam index, rtsp://... or a video file")
    ap.add_argument("--loop", action="store_true", help="loop a video file")
    ap.add_argument("--model", help=f"ST-GCN checkpoint (default {DEFAULT_MODEL.name}, real-data model; "
                    f"{SIM_MODEL.name} with --sim)")
    ap.add_argument("--pose-weights", default="yolov8n-pose.pt")
    ap.add_argument("--imgsz", type=int, default=960, help="YOLO input size; 960 finds small far-away people "
                    "(their heads must be blurred too), 640 is faster")
    ap.add_argument("--object-weights", default="yolov8n.pt",
                    help="products + bags: stock COCO yolov8n.pt, or the fine-tuned cv/deep best.pt; 'none' to skip")
    ap.add_argument("--object-every", type=int, default=3, help="run the object detector every Nth frame")
    ap.add_argument("--no-ambient", action="store_true", help="sim: no random background shoppers")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not a.sim and not (a.camera and a.source):
        ap.error("give --sim, or --camera and --source")
    a.model = a.model or str(SIM_MODEL if a.sim else DEFAULT_MODEL)
    if not Path(a.model).is_file():
        ap.error(f"no model at {a.model}: run python -m edge.train first")
    node = build(a.api, a.secret, a.node, sim=a.sim, camera=a.camera, source=a.source, model=a.model,
                 pose_weights=a.pose_weights, imgsz=a.imgsz, loop=a.loop, ambient=not a.no_ambient,
                 object_weights=None if a.object_weights == "none" else a.object_weights, object_every=a.object_every)
    node.start()
    log.info("edge node %s running %d camera(s) -> %s", a.node, len(node.workers), a.api)
    try:
        while any(w.is_alive() for w in node.workers):
            time.sleep(1)
    except KeyboardInterrupt:
        node.stop()


if __name__ == "__main__":
    main()
