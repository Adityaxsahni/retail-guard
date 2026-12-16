"""Simulated store cameras for hosting and testing without real CCTV.

Each SimCamera draws a simple 2D view of one store section (shelves / racks /
counter) with flat shoppers whose bodies follow the same action programs
as the synthetic training data (edge/synth.py). That picture feeds the edge
pipeline (pose -> ST-GCN -> clips). The staff app draws the same shoppers as a
lit 3D store in the browser instead (web/src/lib/sim3d/), from each actor's
motion track (Actor.motion(), GET /api/cameras/<code>/motion): smooth 60 fps
without any rendering work on a small server. Its pose output is the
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
import collections
import hashlib
import math
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
from datetime import datetime
from zoneinfo import ZoneInfo

from .objects import Obj
from .pose import Person
from .synth import Body, duration, program, wrists_at, _side, REST

W, H = 640, 360
MOTION_FPS = 15        # samples per second in an actor's motion track (the 3D view interpolates between them)
LEAD_S = 2.5           # new shoppers are scheduled this far ahead, so a 3D view polling every ~1 s never sees one pop in
HISTORY_S = 30 * 60    # finished actors' motion is kept this long (3D replay of an incident)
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
    identity: int = None             # who this is (SimFaces makes their face embedding from it)
    bag: tuple = None                # (where, name): where = 11 / 12 (bag on the left / right hip) or 9 / 10 (in a hand)
    items: list = field(default_factory=list)     # (t0, t1, wrists, name, colour, item id): product in hand

    _motion: dict = field(default=None, repr=False)

    @property
    def end(self):
        return self.start + sum(d for _, _, d in self.plan)

    def motion(self):
        """Everything a 3D view needs to draw this actor, at any moment of its visit: the body, its look and
        MOTION_FPS samples of [root x, root y, left wrist (l, f, y), right wrist (l, f, y), walk phase or -1].
        The browser rebuilds the full body from these with the same Body.pose() maths (web/src/lib/sim3d/body.ts),
        so what it draws is what the camera worker classifies. Computed once per actor (a few ms)."""
        if self._motion is None:
            n = int(math.ceil((self.end - self.start) * MOTION_FPS)) + 1
            frames = []
            for i in range(n):
                st = self.state(min(self.start + i / MOTION_FPS, self.end))
                if st is None:
                    break
                root, (wl, wr), phase = st
                frames.append([round(float(root[0]), 1), round(float(root[1]), 1),
                               *[round(float(v), 4) for v in wl], *[round(float(v), 4) for v in wr],
                               round(float(phase), 3) if phase is not None else -1])
            b = self.body
            self._motion = {
                "key": f"{self.track_id}@{self.start:.2f}", "id": int(self.track_id), "t0": round(self.start, 3),
                "t1": round(self.end, 3), "fps": MOTION_FPS,
                "body": {"h": round(b.h, 1), "theta": round(b.theta, 4), "k": round(b.k, 4), "w": round(b.w, 4)},
                "look": int(self.identity if self.identity is not None else self.track_id),
                "shirt": [int(v) for v in self.shirt[::-1]],              # BGR -> RGB
                "bag": [int(self.bag[0]), self.bag[1]] if self.bag else None,
                "items": [[round(t0, 3), round(t1, 3), [int(w) for w in wr], name, [int(v) for v in col[::-1]], int(iid)]
                          for t0, t1, wr, name, col, iid in self.items],
                "watch": bool(self.watch),
                "frames": frames,
            }
        return self._motion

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


def hold_plan(action, variant, steps, key, t_act):
    """When (absolute times) and in which hand the customer holds the product during an act program:
    -> [(t0, t1, wrist keypoint ids, name)]. The simulator draws the product there and reports it as a
    detection, the way YOLO would see it in a real camera."""
    if len(steps) < 2:
        return []
    ends = np.cumsum([s["d"] for s in steps]) + t_act
    l, r = steps[1]["L"], steps[1]["R"]
    f = lambda tgt: -1.0 if tgt is None or callable(tgt) else float(tgt[1])
    hand = (9,) if f(l) >= f(r) else (10,)            # the hand that reached furthest forward (the shelf)
    if action == "CONCEALMENT" and key + 1 < len(steps):
        return [(ends[0] + 0.15, ends[key] + steps[key + 1]["d"] * 0.4, hand, "item")]
    if action == "DAMAGE":
        return [(ends[0] + 0.1, ends[key], (9, 10), "garment")]
    if action == "NORMAL" and variant in ("browse", "basket") and len(steps) >= 4:
        return [(ends[1] - 0.1, ends[3] - 0.05, hand, "item")]
    if action == "NORMAL" and variant == "hold_up" and len(steps) >= 3:
        return [(ends[1] - 0.1, ends[2], (9, 10), "garment")]
    return []


class SimCamera:
    def __init__(self, code, kind, seed=0):
        self.code, self.kind = code, kind
        self.bg = _background(kind)
        self.actors: list[Actor] = []
        self.identities = {}             # track id -> identity of the people in view (SimFaces)
        self.lock = threading.Lock()
        self.rng = np.random.default_rng(seed)
        self.past = collections.deque()  # actors that left the view (motion kept HISTORY_S for 3D replays)

    def add(self, actor):
        with self.lock:
            self.actors.append(actor)

    def busy(self, now, margin=1.0):
        """Is a scripted customer in view (an event-driven edge box runs full rate then)?"""
        with self.lock:
            return any(a.watch and a.start - margin <= now <= a.end + margin for a in self.actors)

    def _retire(self, now):
        """Move actors that have left into `past` (caller holds the lock)."""
        keep = []
        for a in self.actors:
            (keep if now <= a.end + 0.1 else self.past).append(a)
        self.actors = keep
        while self.past and self.past[0].end < now - HISTORY_S:
            self.past.popleft()

    def motion(self, t0, t1, have=()):
        """Actors visible at any time in [t0, t1] (past, present or already scheduled), as Actor.motion() dicts.
        Actors whose key is in `have` come back without their samples (the caller has them)."""
        with self.lock:
            self._retire(time.time())
            acts = [a for a in list(self.past) + self.actors if a.start <= t1 and a.end >= t0]
        out = []
        for a in sorted(acts, key=lambda a: a.start):
            m = a.motion()
            out.append({k: v for k, v in m.items() if k != "frames"} if m["key"] in have else m)
        return out

    def frame(self, now):
        """-> (BGR frame, [Person]) at time `now` (people's heads NOT blurred yet)."""
        img, people, _ = self.frame_full(now)
        return img, people

    def frame_full(self, now):
        """-> (BGR frame, [Person], [Obj]). Objects are what the simulator drew (products in hands, bags),
        with a little box noise: the stand-in for the YOLO object detector."""
        img = self.bg.copy()
        people, objs = [], []
        with self.lock:
            self._retire(now)
            acts = list(self.actors)
        self.identities = {a.track_id: a.identity for a in acts if a.identity is not None}
        acts.sort(key=lambda a: a.state(now)[0][1] if a.state(now) else 0)
        for a in acts:
            st = a.state(now)
            if st is None:
                continue
            root, (wl, wr), phase = st
            k2 = a.body.pose(root, wl, wr, walk_phase=phase)
            self._draw(img, k2, a)
            objs += self._draw_props(img, k2, a, now)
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
        return img, people, objs

    def _noisy(self, box, h):
        return (np.asarray(box, np.float32) + self.rng.normal(0, 0.004 * h, 4)).astype(np.float32)

    def _draw_props(self, img, k, a, now):
        out, h = [], a.body.h
        if a.bag:
            where, name = a.bag
            if where in (11, 12):                     # shoulder bag on a hip, pushed out from the body
                c = k[where] + (k[where] - (k[11] + k[12]) / 2) * 1.6 + [0, 0.03 * h]
            else:                                     # basket / shopping bag in a hand
                c = k[where] + [0, 0.07 * h]
            bw, bh = 0.13 * h, 0.12 * h
            box = [c[0] - bw / 2, c[1] - bh / 2, c[0] + bw / 2, c[1] + bh / 2]
            p1, p2 = tuple(int(v) for v in box[:2]), tuple(int(v) for v in box[2:])
            cv2.rectangle(img, p1, p2, (40, 70, 110), -1, cv2.LINE_AA)
            strap_to = k[5 if where in (11, 9) else 6] if where in (11, 12) else k[where]
            cv2.line(img, (int(c[0]), p1[1]), tuple(int(v) for v in strap_to), (30, 50, 80), 2, cv2.LINE_AA)
            out.append(Obj("bag", self._noisy(box, h), round(float(self.rng.uniform(0.6, 0.9)), 2), name))
        for t0, t1, wrists, name, col, iid in a.items:
            if not t0 <= now <= t1:
                continue
            if len(wrists) == 2:                      # garment held between both hands
                w = k[list(wrists)]
                x1, x2 = w[:, 0].min() - 0.02 * h, w[:, 0].max() + 0.02 * h
                y1, y2 = w[:, 1].min() - 0.02 * h, w[:, 1].max() + 0.16 * h
            else:
                c = k[wrists[0]]
                x1, y1, x2, y2 = c[0] - 0.035 * h, c[1] - 0.06 * h, c[0] + 0.035 * h, c[1] + 0.01 * h
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), col, -1, cv2.LINE_AA)
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (30, 30, 30), 1, cv2.LINE_AA)
            out.append(Obj("product", self._noisy([x1, y1, x2, y2], h), round(float(self.rng.uniform(0.55, 0.95)), 2),
                           name, iid))
        return out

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
        self.max_ambient = 2             # no new background shopper while this many people are in view
        self.next_ambient = {c.code: 0.0 for c in cameras}
        self.next_customer = 2001
        self.side_effects = []          # (due_ts, callable) run by the worker
        self.log = []
        self.prop_rng = np.random.default_rng(seed + 1)   # bags / product colours (own stream: scenarios unchanged)
        self.next_item = 1
        self.regulars = 40               # ambient shoppers: half are one of 40 regulars (repeat visits)
        self.next_identity = 1000

    def _ambient_identity(self):
        if self.prop_rng.random() < 0.5:
            return int(self.prop_rng.integers(1, self.regulars + 1))
        self.next_identity += 1
        return self.next_identity

    @staticmethod
    def customer_identity(code):
        """A pass holder looks the same every visit."""
        return 100 + int(hashlib.sha1(str(code).encode()).hexdigest()[:6], 16) % 800

    def _items(self, action, variant, steps, key, t_act, sku=None):
        out = []
        for t0, t1, wrists, name in hold_plan(action, variant, steps, key, t_act):
            col = tuple(int(v) for v in self.prop_rng.integers(40, 230, 3))
            out.append((t0, t1, wrists, sku or name, col, self.next_item))
            self.next_item += 1
        return out

    def _body(self, y=237.0):
        """A shopper whose hip line is at image row y. Size follows distance from the camera (lower in the
        picture = nearer = bigger), +-7% for tall and short people; the same random draws as before, so
        scenarios replay the same."""
        u = float(self.rng.uniform(150, 210))
        h = (178.0 + (y - 237.0) * 1.3) * (0.93 + 0.14 * (u - 150) / 60)
        return Body(self.rng, h=h, theta=float(self.rng.choice([-1, 1]) * self.rng.uniform(0.9, 1.4)))

    def _walk(self, x0, x1, y, speed=60.0):
        return ("walk", {"from": np.float32([x0, y]), "to": np.float32([x1, y])}, abs(x1 - x0) / speed)

    def tick(self, now):
        """Ambient shoppers (normal behaviour only)."""
        if not self.ambient:
            return
        for code, cam in self.cams.items():
            if now < self.next_ambient[code] or len(cam.actors) >= self.max_ambient:
                continue
            self.next_ambient[code] = now + float(self.rng.uniform(*self.ambient_gap))
            y = float(self.rng.uniform(215, 260))
            body = self._body(y)
            d = 1 if self.rng.random() < 0.5 else -1
            body.theta = abs(body.theta) * d
            x0, x1 = (-40, W + 40) if d > 0 else (W + 40, -40)
            if cam.kind in ("grocery", "apparel", "electronics") and self.rng.random() < 0.6:
                mid = float(self.rng.uniform(200, 440))
                v, steps, key = program("NORMAL", self.rng, variant=str(self.rng.choice(["browse", "basket", "hold_up"]))
                                        if cam.kind == "apparel" else str(self.rng.choice(["browse", "basket"])))
                plan = [self._walk(x0, mid, y), ("act", {"at": np.float32([mid, y]), "steps": steps}, duration(steps)),
                        self._walk(mid, x1, y)]
            else:
                v, steps, key = None, [], 0
                plan = [self._walk(x0, x1, y, float(self.rng.uniform(50, 80)))]
            self.next_track += 1
            t0 = now + LEAD_S
            a = Actor(self.next_track, body, SHIRTS[int(self.rng.integers(len(SHIRTS)))], plan, t0)
            if v:
                a.items = self._items("NORMAL", v, steps, key, t0 + plan[0][2])
            a.bag = self._ambient_bag(v, steps)
            a.identity = self._ambient_identity()
            cam.add(a)

    def _ambient_bag(self, variant, steps):
        if variant == "basket" and steps:
            return self._basket_hand(steps)
        return (int(self.prop_rng.choice([11, 12])), "bag") if self.prop_rng.random() < 0.35 else None

    @staticmethod
    def _basket_hand(steps):
        """basket variant: the hand that stays put (the other one reaches the shelf) holds the basket."""
        l, r = steps[1]["L"], steps[1]["R"]
        f = lambda t: -1.0 if t is None or callable(t) else float(t[1])
        return (10 if f(l) >= f(r) else 9), "basket"

    def scenario(self, kind, customer_code=None, camera_kind=None, start=None):
        """Start a scripted customer. Returns a description (shown in the staff app after a walk-through)."""
        real = time.time()
        now = start or real + LEAD_S       # live: a moment ahead, so 3D views have the shopper before they appear
        ref = now if start else real
        code = customer_code or f"C-{self.next_customer}"
        self.next_customer += 1
        self.next_track += 1
        tid = self.next_track
        y = 240.0
        body = self._body(y)
        body.theta = abs(body.theta)
        shirt = SHIRTS[int(self.rng.integers(len(SHIRTS)))]
        t = now
        # 1) entry: walk in, scan pass (check-in binds this track id to the pass code)
        if "entry" in self.by_kind:
            plan = [self._walk(-40, 300, y), ("act", {"at": np.float32([300, y]), "steps": [{"d": 1.2, "L": None,
                    "R": None}]}, 1.2), self._walk(300, W + 40, y)]
            self.by_kind["entry"].add(Actor(tid, body, shirt, plan, t, code, identity=self.customer_identity(code)))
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
        actor = Actor(tid, body, shirt, plan, t, code, watch=True, identity=self.customer_identity(code))
        cam.add(actor)
        skus = SECTIONS.get(cam.kind, {}).get("skus") or SECTIONS["grocery"]["skus"]
        pick_at = t + plan[0][2] + sum(s["d"] for s in steps[:2])
        if kind in ("conceal", "normal", "damage"):
            sku = skus[0] if kind != "normal" else skus[1]
            self.side_effects.append((pick_at, ("pick", {"track_id": tid, "sku": sku, "camera_code": cam.code})))
        if kind == "normal":
            self.side_effects.append((pick_at + 0.5, ("pick", {"track_id": tid, "sku": skus[2], "camera_code": cam.code})))
        actor.items = self._items(action, variant, steps, key, t + plan[0][2],
                                  sku=(skus[0] if kind != "normal" else skus[1]) if kind != "hard_negative" else None)
        if variant == "bag":
            actor.bag = (12 if any(w == (9,) for _, _, w, *_ in actor.items) else 11, "bag")
        elif variant == "basket":
            actor.bag = self._basket_hand(steps)
        t_cam, walk_in = t, plan[0][2]
        t += sum(d for _, _, d in plan)
        # 3) walk to billing
        if "billing" in self.by_kind:
            plan = [self._walk(-40, 170, y + 10), ("act", {"at": np.float32([170, y + 10]),
                                                           "steps": [{"d": 3.0, "L": None, "R": None}]}, 3.0),
                    self._walk(170, W + 40, y + 10)]                      # pays, then walks out
            self.by_kind["billing"].add(Actor(tid, body, shirt, plan, t + 0.5, code, identity=self.customer_identity(code)))
        desc = {"scenario": kind, "customer_code": code, "track_id": tid, "camera": cam.code, "variant": variant,
                "starts_in_s": round(t_cam - ref, 1), "action_at_s": round(t_cam - ref + walk_in, 1),
                "expect_alert": kind in ("conceal", "damage")}
        self.log.append(desc)
        return desc

    def due_side_effects(self, now):
        due = [e for e in self.side_effects if e[0] <= now]
        self.side_effects = [e for e in self.side_effects if e[0] > now]
        return [e[1] for e in due]
