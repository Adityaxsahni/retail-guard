"""Turn person and product tracks into pick / conceal events and a temporary
virtual cart per tracked person.

Idea, in plain words:
  * A product is HELD by a person when most of its box sits inside that
    person's box (grown a little for the arms) AND it has moved away from where
    it was first seen. Shelf items behind a customer overlap the person box too,
    but they do not move, so they are not counted.
  * A held product that is held long enough is a PICK (it goes in that
    person's cart).
  * A picked product that is seen again, no longer held and away from the
    person's body, for `putback_s` is a PUT-BACK (it leaves the cart again).
  * A held product whose track VANISHES while it was on the person's body (or
    inside a bag next to them), while the person is still in view, and that
    does not reappear nearby soon after, is a possible CONCEAL.

This is Step 4's rule layer on top of the detector. Step 5 replaces the
"vanish" guess with hand keypoints (MediaPipe) and an LSTM.
"""
from collections import defaultdict

import numpy as np

from .config import DeepConfig


def _ioa(inner, outer):
    """Share of box `inner` that lies inside box `outer` (x1, y1, x2, y2)."""
    x1, y1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    x2, y2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    a = max(0.0, inner[2] - inner[0]) * max(0.0, inner[3] - inner[1])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) / a if a > 0 else 0.0


def _center(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


class InteractionTracker:
    def __init__(self, cfg: DeepConfig, fps: float, rules=None):
        self.cfg, self.fps = cfg, fps
        self.rules = rules or cfg.rules
        self.f = -1
        self.persons = {}            # pid -> {"box", "last_f", "first_f", "frames"}
        self.products = {}           # qid -> state dict
        self.events = []             # dicts: frame, t, type, person, product, held_s
        self.vanish_held = []        # held_s of every confirmed vanish (kept for --fit)
        self.cart = defaultdict(list)  # pid -> [qid, ...], the Step 6 virtual cart hook
        self.frames_with_person = 0
        self.wait = max(1, int(round(max(cfg.confirm_s, cfg.reappear_s) * fps)))
        self.confirm = max(1, int(round(cfg.confirm_s * fps)))

    # ------------------------------------------------------------------ helpers
    def _grown(self, b):
        m = self.cfg.hand_margin * (b[2] - b[0])
        return (b[0] - m, b[1], b[2] + m, b[3])

    def _on_body(self, pos, pbox, bags):
        c = self.cfg
        w, h = pbox[2] - pbox[0], pbox[3] - pbox[1]
        bx1, bx2 = pbox[0] + c.body_x[0] * w, pbox[0] + c.body_x[1] * w
        by1, by2 = pbox[1] + c.body_y[0] * h, pbox[1] + c.body_y[1] * h
        if bx1 <= pos[0] <= bx2 and by1 <= pos[1] <= by2:
            return True
        g = self._grown(pbox)
        for bag in bags:  # inside a bag that touches this person
            if bag[0] <= pos[0] <= bag[2] and bag[1] <= pos[1] <= bag[3] and _ioa(bag[:4], g) > 0.3:
                return True
        return False

    def _event(self, kind, pid, qid, held_s):
        self.events.append({"frame": self.f, "t": round(self.f / self.fps, 2), "type": kind,
                            "person": int(pid), "product": int(qid), "held_s": round(held_s, 2)})

    # --------------------------------------------------------------- per frame
    def update(self, tracks):
        """tracks: output of Detector.step for one frame."""
        c, self.f = self.cfg, self.f + 1
        f = self.f
        persons, products, bags = tracks["person"], tracks["product"], tracks["bag"]
        if len(persons):
            self.frames_with_person += 1
        for p in persons:
            pid = int(p[4])
            st = self.persons.setdefault(pid, {"first_f": f, "frames": 0})
            st.update(box=p[:4].copy(), last_f=f)
            st["frames"] += 1

        for q in products:
            qid, qbox = int(q[4]), q[:4]
            st = self.products.get(qid)
            if st is None:
                st = self.products[qid] = {"first_c": _center(qbox), "first_f": f, "held": defaultdict(int),
                                           "picked": False, "vanish_checked": False, "free": 0,
                                           "base": defaultdict(int)}
            st.update(box=qbox.copy(), last_f=f, holder=None)
            # who holds it this frame?
            best, best_ioa = None, c.hold_ioa
            for p in persons:
                pbox = p[:4]
                if _area(qbox) > c.max_product_area * _area(pbox):
                    continue
                v = _ioa(qbox, self._grown(pbox))
                if v >= best_ioa:
                    best, best_ioa = p, v
            if best is not None:
                ph = best[3] - best[1]
                if np.linalg.norm(_center(qbox) - st["first_c"]) >= c.move_frac * ph:
                    pid = int(best[4])
                    st["holder"] = pid
                    st["last_holder"], st["last_holder_box"] = pid, best[:4].copy()
                    st["last_bags"] = bags.copy()
                    st["held"][pid] += 1
                    held_s = st["held"][pid] / self.fps
                    since = (st["held"][pid] - st["base"][pid]) / self.fps   # held since the last put-back
                    if not st["picked"] and since >= self.rules["pick_held_s"]:
                        st["picked"] = True
                        self.cart[pid].append(qid)
                        self._event("pick", pid, qid, held_s)
            self._check_putback(qid, st, persons, bags)

        # products that vanished `wait` frames ago: possible conceal?
        for qid, st in self.products.items():
            if not st["vanish_checked"] and f - st["last_f"] >= self.wait:
                self._check_vanish(qid, st, end_of_clip=False)

    def _check_putback(self, qid, st, persons, bags):
        """A picked product that sits, not held, away from its picker's body for
        putback_s is back on a shelf: it leaves that person's cart (Step 6)."""
        if not st["picked"] or st["holder"] is not None:
            st["free"] = 0
            return
        pid = st["last_holder"]
        pbox = next((p[:4] for p in persons if int(p[4]) == pid), st["last_holder_box"])
        if self._on_body(_center(st["box"]), pbox, bags):
            st["free"] = 0
            return
        st["free"] += 1
        if st["free"] >= max(1, int(round(self.cfg.putback_s * self.fps))):
            held_s = st["held"][pid] / self.fps
            st["picked"], st["free"] = False, 0
            st["base"][pid] = st["held"][pid]      # it may be picked again later
            if qid in self.cart[pid]:
                self.cart[pid].remove(qid)
            self._event("putback", pid, qid, held_s)

    def _check_vanish(self, qid, st, end_of_clip):
        st["vanish_checked"] = True
        pid = st.get("holder")   # holder on the last frame the product was seen
        if pid is None:
            return  # not held at the moment it disappeared
        pos = _center(st["box"])
        if not self._on_body(pos, st["last_holder_box"], st.get("last_bags", [])):
            return  # left the person's body area (back on a shelf, or out of view)
        person = self.persons.get(pid)
        need = st["last_f"] + (min(self.confirm, self.f - st["last_f"]) if end_of_clip else self.confirm)
        if person is None or person["last_f"] < need or (end_of_clip and self.f == st["last_f"]):
            return  # the person left too, so the product probably just went out of frame with them
        h = st["last_holder_box"][3] - st["last_holder_box"][1]
        for oid, o in self.products.items():  # did it reappear nearby (e.g. new track ID)?
            if oid != qid and o["first_f"] > st["last_f"] and \
                    np.linalg.norm(o["first_c"] - pos) < self.cfg.reappear_dist * h:
                return
        held_s = st["held"][pid] / self.fps
        self.vanish_held.append(held_s)
        if held_s >= self.rules["conceal_held_s"]:
            self._event("conceal", pid, qid, held_s)

    def finish(self):
        """Call once after the last frame. Returns clip features and series for the rules."""
        for qid, st in self.products.items():
            if not st["vanish_checked"] and st["last_f"] < self.f:
                self._check_vanish(qid, st, end_of_clip=True)
        n = self.f + 1
        held = [max(st["held"].values(), default=0) / self.fps for st in self.products.values()]
        feats = {
            "frames": float(n),
            "person_frac": self.frames_with_person / n if n else 0.0,
            "n_person_ids": float(len(self.persons)),
            "n_product_ids": float(len(self.products)),
            "max_held_s": float(max(held, default=0.0)),
            "n_vanish": float(len(self.vanish_held)),
            "max_vanish_held_s": float(max(self.vanish_held, default=0.0)),
        }
        series = {"held": held, "vanish_held": list(self.vanish_held), "fps": self.fps}
        return feats, series
