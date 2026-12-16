"""Simulated store cameras for hosting and testing without real CCTV.

Each SimCamera draws a cartoon view of one store section (shelves / racks /
counter) with cartoon shoppers whose bodies follow the same action programs
as the synthetic training data (edge/synth.py). Its pose output is the
ground-truth skeleton plus noise: a STAND-IN for YOLOv8-pose, which cannot see
cartoon people. With a real camera, `--pose yolo` is used instead and
everything after the pose step is the same code.

The SimDirector keeps a few ordinary shoppers walking around every camera
and plays scripted scenarios on request (Health -> commissioning walk-through in the staff app,
POST /api/system/walkthrough, or the hosted store's shoppers in server/live.py):

    conceal      customer scans pass at the entry, picks an item, hides it
    damage       customer tears a garment on the apparel floor
    normal       customer browses and puts an item in the basket (no alert)
    hard_negative  customer puts their own phone in a pocket (should NOT alert)

Track ids are kept the same across cameras for a customer (a stand-in for
cross-camera re-identification, which a real multi-camera store would need;
see docs: limitations).
"""
import math
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
from datetime import datetime
from zoneinfo import ZoneInfo

from .pose import Person
from .synth import Body, duration, program, wrists_at, _side, REST

W, H = 640, 360
STORE_TZ = ZoneInfo("Asia/Kolkata")   # overlay clock in store time, like a real DVR
SECTIONS = {
    "entry": {"title": "ENTRANCE", "color": (90, 120, 160)},
    "grocery": {"title": "GROCERY", "color": (60, 140, 90), "skus": ["8901058000290", "8901063010185", "8901725133979"]},
    "apparel": {"title": "APPAREL", "color": (140, 80, 150), "skus": ["APP-SCARF-01", "APP-TSHIRT-M", "APP-JEANS-32"]},
    "electronics": {"title": "ELECTRONICS", "color": (150, 110, 50), "skus": ["ELE-EARBUDS", "ELE-CABLE-C", "ELE-PWRBANK"]},
    "billing": {"title": "BILLING", "color": (70, 90, 120)},
}
SHIRTS = [(60, 60, 200), (200, 120, 40), (40, 160, 60), (150, 60, 150), (40, 140, 200), (90, 90, 90), (30, 200, 200)]


def _background(kind):
    rng = np.random.default_rng(abs(hash(kind)) % 2**32)
    img = np.zeros((H, W, 3), np.uint8)
    for y in range(H):                                     # wall / floor
        img[y] = (200 - y // 6, 205 - y // 6, 210 - y // 7) if y < 150 else (150 + (y - 150) // 5,) * 3
    for x in range(0, W, 40):
        cv2.line(img, (x, 150), (int(320 + (x - 320) * 1.8), H), (140, 140, 140), 1)
    c = SECTIONS[kind]["color"]
    if kind == "entry":
        cv2.rectangle(img, (230, 30), (410, 150), (120, 100, 70), -1)
        cv2.rectangle(img, (240, 40), (400, 150), (210, 230, 240), -1)
        cv2.rectangle(img, (450, 90), (480, 150), (60, 60, 60), -1)              # pass scanner
        cv2.putText(img, "SCAN PASS", (430, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (40, 40, 40), 1)
    elif kind == "billing":
        for x0 in (80, 380):
            cv2.rectangle(img, (x0, 120), (x0 + 180, 175), (110, 80, 50), -1)
            cv2.rectangle(img, (x0 + 120, 95), (x0 + 160, 122), (40, 40, 40), -1)
    elif kind == "apparel":
        for x0 in (20, 230, 440):
            cv2.line(img, (x0, 45), (x0 + 180, 45), (80, 80, 80), 3)
            for i in range(9):
                col = tuple(int(v) for v in rng.integers(60, 230, 3))
                cv2.rectangle(img, (x0 + 5 + i * 19, 47), (x0 + 20 + i * 19, 120), col, -1)
    else:
        for x0 in (10, 220, 430):
            cv2.rectangle(img, (x0, 20), (x0 + 200, 150), (120, 100, 80), -1)
            for row in range(4):
                y0 = 28 + row * 31
                cv2.rectangle(img, (x0 + 4, y0 + 24), (x0 + 196, y0 + 28), (90, 70, 50), -1)
                for i in range(12):
                    col = tuple(int(np.clip(v + rng.integers(-50, 50), 30, 240)) for v in c)
                    cv2.rectangle(img, (x0 + 6 + i * 16, y0 + 6), (x0 + 18 + i * 16, y0 + 24), col, -1)
    return img


@dataclass
class Actor:
    track_id: int
    body: Body
    shirt: tuple
    plan: list                       # [(kind, params, duration_s)]
    start: float
    customer_code: str = None
    watch: bool = False              # scripted action: an event-driven edge box processes this one at full rate
    events: list = field(default_factory=list)    # (offset_s, kind, payload) side effects (cart picks)
    fired: set = field(default_factory=set)

    @property
    def end(self):
        return self.start + sum(d for _, _, d in self.plan)

    def state(self, now):
        """-> (root_xy, wrists, walk_phase) or None when gone."""
        t = now - self.start
        if t < 0 or now > self.end:
            return None
        acc = 0.0
        for kind, p, d in self.plan:
            if t <= acc + d:
                lt = t - acc
                if kind == "walk":
                    a = lt / d
                    root = p["from"] + (p["to"] - p["from"]) * a
                    rest = (_side(REST, 1), _side(REST, -1))
                    return root, rest, lt * 7.5
                if kind == "act":
                    return p["at"], wrists_at(p["steps"], lt), None
            acc += d
        return None


class SimCamera:
    def __init__(self, code, kind, seed=0):
        self.code, self.kind = code, kind
        self.bg = _background(kind)
        self.actors: list[Actor] = []
        self.lock = threading.Lock()
        self.rng = np.random.default_rng(seed)

    def add(self, actor):
        with self.lock:
            self.actors.append(actor)

    def busy(self, now, margin=1.0):
        """Is a scripted customer in view (an event-driven edge box runs full rate then)?"""
        with self.lock:
            return any(a.watch and a.start - margin <= now <= a.end + margin for a in self.actors)

    def frame(self, now):
        """-> (BGR frame, [Person]) at time `now` (people's heads NOT blurred yet)."""
        img = self.bg.copy()
        people = []
        with self.lock:
            self.actors = [a for a in self.actors if now <= a.end + 0.1]
            acts = list(self.actors)
        acts.sort(key=lambda a: a.state(now)[0][1] if a.state(now) else 0)
        for a in acts:
            st = a.state(now)
            if st is None:
                continue
            root, (wl, wr), phase = st
            k2 = a.body.pose(root, wl, wr, walk_phase=phase)
            self._draw(img, k2, a)
            kp = np.zeros((17, 3), np.float32)
            kp[:, :2] = k2 + self.rng.normal(0, 0.006 * a.body.h, (17, 2))
            kp[:, 2] = self.rng.uniform(0.6, 1.0, 17)
            x1, y1 = k2.min(0) - 8
            x2, y2 = k2.max(0) + 8
            people.append(Person(a.track_id, kp, np.array([x1, y1, x2, y2], np.float32)))
        cv2.rectangle(img, (0, 0), (W, 18), (20, 20, 20), -1)
        cv2.putText(img, f"{self.code}  {datetime.fromtimestamp(now, STORE_TZ):%d-%m-%Y %H:%M:%S}", (6, 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(img, "SIMULATED", (W - 82, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (80, 200, 255), 1, cv2.LINE_AA)
        return img, people

    @staticmethod
    def _draw(img, k, a):
        k = k.astype(int)
        th = max(3, int(a.body.h / 22))
        pants = (60, 50, 40)
        for i, j in ((11, 13), (13, 15), (12, 14), (14, 16)):
            cv2.line(img, tuple(k[i]), tuple(k[j]), pants, th + 1, cv2.LINE_AA)
        torso = np.array([k[5], k[6], k[12], k[11]])
        cv2.fillConvexPoly(img, cv2.convexHull(torso), a.shirt, cv2.LINE_AA)
        for i, j in ((5, 7), (7, 9), (6, 8), (8, 10)):
            cv2.line(img, tuple(k[i]), tuple(k[j]), a.shirt, th, cv2.LINE_AA)
        for w in (9, 10):
            cv2.circle(img, tuple(k[w]), th // 2 + 1, (150, 180, 220), -1, cv2.LINE_AA)
        hc = ((k[3] + k[4]) // 2 + k[0]) // 2
        cv2.circle(img, tuple(hc), int(a.body.h * 0.065), (140, 170, 210), -1, cv2.LINE_AA)
        cv2.circle(img, tuple(hc - [0, int(a.body.h * 0.03)]), int(a.body.h * 0.06), (40, 40, 50), -1, cv2.LINE_AA)


class SimDirector:
    """Owns the simulated cameras of one edge node and the scripted scenarios."""

    def __init__(self, cameras, seed=7, ambient=True):
        self.cams = {c.code: c for c in cameras}
        self.by_kind = {c.kind: c for c in cameras}
        self.rng = np.random.default_rng(seed)
        self.next_track = 100
        self.ambient = ambient
        self.ambient_gap = (6.0, 14.0)  # seconds between background shoppers per camera
        self.next_ambient = {c.code: 0.0 for c in cameras}
        self.next_customer = 2001
        self.side_effects = []          # (due_ts, callable) run by the worker
        self.log = []

    def _body(self):
        return Body(self.rng, h=float(self.rng.uniform(150, 210)), theta=float(self.rng.choice([-1, 1]) *
                                                                                 self.rng.uniform(0.9, 1.4)))

    def _walk(self, x0, x1, y, speed=60.0):
        return ("walk", {"from": np.float32([x0, y]), "to": np.float32([x1, y])}, abs(x1 - x0) / speed)

    def tick(self, now):
        """Ambient shoppers (normal behaviour only)."""
        if not self.ambient:
            return
        for code, cam in self.cams.items():
            if now < self.next_ambient[code] or len(cam.actors) >= 2:
                continue
            self.next_ambient[code] = now + float(self.rng.uniform(*self.ambient_gap))
            body = self._body()
            y = float(self.rng.uniform(215, 260))
            d = 1 if self.rng.random() < 0.5 else -1
            body.theta = abs(body.theta) * d
            x0, x1 = (-40, W + 40) if d > 0 else (W + 40, -40)
            if cam.kind in ("grocery", "apparel", "electronics") and self.rng.random() < 0.6:
                mid = float(self.rng.uniform(200, 440))
                _, steps, _ = program("NORMAL", self.rng, variant=str(self.rng.choice(["browse", "basket", "hold_up"]))
                                      if cam.kind == "apparel" else str(self.rng.choice(["browse", "basket"])))
                plan = [self._walk(x0, mid, y), ("act", {"at": np.float32([mid, y]), "steps": steps}, duration(steps)),
                        self._walk(mid, x1, y)]
            else:
                plan = [self._walk(x0, x1, y, float(self.rng.uniform(50, 80)))]
            self.next_track += 1
            cam.add(Actor(self.next_track, body, SHIRTS[int(self.rng.integers(len(SHIRTS)))], plan, now))

    def scenario(self, kind, customer_code=None, camera_kind=None, start=None):
        """Start a scripted customer. Returns a description (shown in the staff app after a walk-through)."""
        now = start or time.time()
        code = customer_code or f"C-{self.next_customer}"
        self.next_customer += 1
        self.next_track += 1
        tid = self.next_track
        body = self._body()
        body.theta = abs(body.theta)
        shirt = SHIRTS[int(self.rng.integers(len(SHIRTS)))]
        y = 240.0
        t = now
        # 1) entry: walk in, scan pass (check-in binds this track id to the pass code)
        if "entry" in self.by_kind:
            plan = [self._walk(-40, 300, y), ("act", {"at": np.float32([300, y]), "steps": [{"d": 1.2, "L": None,
                    "R": None}]}, 1.2), self._walk(300, W + 40, y)]
            self.by_kind["entry"].add(Actor(tid, body, shirt, plan, t, code))
            self.side_effects.append((t + plan[0][2] + 0.5, ("checkin", {"customer_code": code, "camera_kind": "entry",
                                                                         "track_id": tid})))
            t += sum(d for _, _, d in plan) + 0.5
        sec = camera_kind or {"conceal": "electronics", "damage": "apparel", "normal": "grocery",
                              "hard_negative": "grocery"}[kind]
        cam = self.by_kind.get(sec) or next(iter(self.cams.values()))
        action, variant = {"conceal": ("CONCEALMENT", str(self.rng.choice(["pocket", "jacket", "bag"]))),
                           "damage": ("DAMAGE", "pull_apart"), "normal": ("NORMAL", "basket"),
                           "hard_negative": ("NORMAL", "phone_pocket")}[kind]
        _, steps, key = program(action, self.rng, variant=variant)
        if kind == "damage":           # make the tearing last long enough to be seen clearly
            steps[key]["d"] = max(steps[key]["d"], 2.2)
        mid = 320.0
        plan = [self._walk(-40, mid, y), ("act", {"at": np.float32([mid, y]), "steps": steps}, duration(steps) + 0.6),
                self._walk(mid, W + 40, y)]
        cam.add(Actor(tid, body, shirt, plan, t, code, watch=True))
        skus = SECTIONS.get(cam.kind, {}).get("skus") or SECTIONS["grocery"]["skus"]
        pick_at = t + plan[0][2] + sum(s["d"] for s in steps[:2])
        if kind in ("conceal", "normal", "damage"):
            sku = skus[0] if kind != "normal" else skus[1]
            self.side_effects.append((pick_at, ("pick", {"track_id": tid, "sku": sku, "camera_code": cam.code})))
        if kind == "normal":
            self.side_effects.append((pick_at + 0.5, ("pick", {"track_id": tid, "sku": skus[2], "camera_code": cam.code})))
        t_cam, walk_in = t, plan[0][2]
        t += sum(d for _, _, d in plan)
        # 3) walk to billing
        if "billing" in self.by_kind:
            plan = [self._walk(-40, 170, y + 10), ("act", {"at": np.float32([170, y + 10]),
                                                           "steps": [{"d": 3.0, "L": None, "R": None}]}, 3.0)]
            self.by_kind["billing"].add(Actor(tid, body, shirt, plan, t + 0.5, code))
        desc = {"scenario": kind, "customer_code": code, "track_id": tid, "camera": cam.code, "variant": variant,
                "starts_in_s": round(t_cam - now, 1), "action_at_s": round(t_cam - now + walk_in, 1),
                "expect_alert": kind in ("conceal", "damage")}
        self.log.append(desc)
        return desc

    def due_side_effects(self, now):
        due = [e for e in self.side_effects if e[0] <= now]
        self.side_effects = [e for e in self.side_effects if e[0] > now]
        return [e[1] for e in due]
