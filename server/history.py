"""Store history: the last few days of trading for a fresh installation.

A new server starts with an empty database. So that the staff app, reports and
plain-language search have something to work on from the first sign-in, this writes
a realistic history for the configured store through the same business rules the
live system uses (services.py): visits checked in at the gate, items picked, tills
billed, incidents raised with a 10 s clip, holds put on and released by a supervisor,
and an audit trail. Times are written with `frozen_at`, so every row carries the
moment it "happened".

Clips are rendered by the camera simulator (edge/sim.py) at the incident's own time,
with heads blurred, exactly like the live edge pipeline does.

    python -m server.history --days 7          # into DATABASE_URL (skips if incidents exist)

Everything written here is simulated store activity. The README says so.
"""
import argparse
import logging
import uuid
from datetime import datetime, time as dtime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import sqlalchemy as sa

from . import services as svc
from .models import PosLock, Product, SecurityIncident, User, frozen_at

log = logging.getLogger("history")
TZ = ZoneInfo("Asia/Kolkata")
OPEN_AT, CLOSE_AT = dtime(10, 0), dtime(21, 30)

NOTES = {
    "surrendered": ["Customer took the item out of the bag at the counter and put it back.",
                    "Item returned to the shelf; customer apologised.",
                    "Earbuds handed back at the counter, billed the rest."],
    "paid": ["Customer said they forgot it was in the pocket and paid for it.",
             "Item added to the bill at the counter.",
             "Paid for the damaged item, no further action."],
    "clear": ["Checked the clip: put their own phone in the pocket.",
              "Checked the clip: adjusting their own bag, nothing taken.",
              "Folding the scarf back on the rack, not damage.",
              "Normal shopper, false alarm."],
    "escalate": ["Customer left before review; owner to check with the security guard tomorrow."],
}


class _Staff:
    """What services.* needs from a signed-in user."""

    def __init__(self, u: User):
        self.id, self.username, self.role = u.id, u.username, u.role


def render_clip(kind, event_utc: datetime, rng, customer_code=None):
    """Render the 10 s clip (5 s before, 5 s after) of a scripted scenario at `event_utc`.
    -> (bytes, meta, camera_code, confidence)."""
    from edge.ring_buffer import blur_heads, encode_mp4
    from edge.sim import SimCamera, SimDirector

    cam_kind = {"conceal": "electronics", "damage": "apparel", "ambient": "apparel"}[kind]
    if kind == "conceal" and rng.random() < 0.35:
        cam_kind = "grocery"
    code = {"electronics": "CAM-1-ELECTRO", "apparel": "CAM-1-APPAREL", "grocery": "CAM-G-GROCERY"}[cam_kind]
    cam = SimCamera(code, cam_kind, seed=int(rng.integers(1 << 30)))
    director = SimDirector([cam], seed=int(rng.integers(1 << 30)), ambient=False)
    t0 = event_utc.timestamp() - 30
    scen = {"conceal": "conceal", "damage": "damage", "ambient": "hard_negative"}[kind]
    d = director.scenario(scen, customer_code, camera_kind=cam_kind, start=t0)
    ev = t0 + d["action_at_s"] + 2.0
    shift = event_utc.timestamp() - ev           # move the scene so the action lands on event_utc
    for a in cam.actors:
        a.start += shift
    if rng.random() < 0.5:                       # someone else walking past
        director.ambient = True
        director.next_ambient[code] = event_utc.timestamp() - 6
        director.tick(event_utc.timestamp() - 6)
    frames, fps = [], 10.0
    ts = np.arange(event_utc.timestamp() - 5, event_utc.timestamp() + 5, 1 / fps)
    for t in ts:
        img, people = cam.frame(float(t))
        frames.append(blur_heads(img, people))
    data, codec, mime = encode_mp4(frames, fps, frames[0].shape[1], frames[0].shape[0])
    meta = {"mime_type": mime, "codec": codec, "width": frames[0].shape[1], "height": frames[0].shape[0],
            "fps": fps, "frame_count": len(frames), "duration_s": round(len(frames) / fps, 2),
            "pre_event_s": 5.0, "post_event_s": 4.9, "started_ts": float(ts[0]), "ended_ts": float(ts[-1]),
            "faces_blurred": True}
    conf = float(np.clip(rng.normal(0.88 if kind != "ambient" else 0.78, 0.06), 0.71, 0.99))
    return data, meta, code, conf


def _local(day, t: dtime):
    return datetime.combine(day, t, TZ).astimezone(timezone.utc)


class Writer:
    def __init__(self, db, bus, media_dir, rng):
        self.db, self.bus, self.media_dir, self.rng = db, bus, media_dir, rng
        users = {u.username: u for u in db.scalars(sa.select(User))}
        self.cashiers = [_Staff(users[u]) for u in ("cashier", "cashier2") if u in users]
        self.supers = [_Staff(users[u]) for u in ("supervisor", "shiftlead") if u in users]
        self.products = list(db.scalars(sa.select(Product)))
        self.by_cat = {}
        for p in self.products:
            self.by_cat.setdefault(p.category, []).append(p)
        self.next_code = 1001
        self.model_name = "st-gcn (synthetic skeletons v2)"

    def pick(self, seq):
        return seq[int(self.rng.integers(len(seq)))]

    def code(self):
        c = f"C-{self.next_code}"
        self.next_code += 1
        return c

    def at(self, when, fn, *a, **kw):
        with frozen_at(when):
            out = fn(*a, **kw)
            self.db.flush()
        return out

    def basket(self, n):
        cats = ["Grocery"] * 5 + ["Dairy", "Snacks", "Beverages", "Home care", "Personal care"] * 2 + ["Apparel",
                                                                                                    "Electronics"]
        out = []
        for _ in range(n):
            out.append(self.pick(self.by_cat.get(self.pick(cats)) or self.products))
        return out

    # ---------------------------------------------------------------- one ordinary visit
    def visit(self, t_in, unscanned=False):
        code = self.code()
        till = int(self.rng.integers(len(self.cashiers)))
        cashier, term = self.cashiers[till], f"POS-{till + 1}"
        self.at(t_in, svc.checkin, self.db, self.bus, code, "CAM-G-ENTRY")
        items = self.basket(int(self.rng.integers(1, 7)))
        t = t_in
        for p in items:
            t += timedelta(seconds=float(self.rng.uniform(30, 240)))
            self.at(t, svc.cart_event, self.db, self.bus, "pick", customer_code=code, sku=p.sku,
                    camera_code="CAM-G-GROCERY" if p.category not in ("Apparel", "Electronics") else
                    ("CAM-1-APPAREL" if p.category == "Apparel" else "CAM-1-ELECTRO"))
        t += timedelta(seconds=float(self.rng.uniform(60, 300)))
        self.at(t, svc.check_flag, self.db, self.bus, term, code, cashier)
        lines = [{"sku": p.sku, "qty": 1} for p in items]
        if unscanned and len(lines) > 1:
            lines = lines[:-1]
        t += timedelta(seconds=float(self.rng.uniform(40, 150)))
        return self.at(t, svc.checkout, self.db, self.bus, term, code, lines, cashier, accept_missing=unscanned), t

    # ---------------------------------------------------------------- a visit with an alert
    def incident_visit(self, t_in, kind, decide):
        """kind: conceal | damage | ambient. decide: clear | surrendered | paid | escalate | None (leave open)."""
        code = None if kind == "ambient" else self.code()
        till = int(self.rng.integers(len(self.cashiers)))
        cashier, term = self.cashiers[till], f"POS-{till + 1}"
        t = t_in
        if code:
            self.at(t, svc.checkin, self.db, self.bus, code, "CAM-G-ENTRY")
            for p in self.basket(int(self.rng.integers(0, 3))):
                t += timedelta(seconds=float(self.rng.uniform(30, 200)))
                self.at(t, svc.cart_event, self.db, self.bus, "pick", customer_code=code, sku=p.sku,
                        camera_code="CAM-G-GROCERY")
        t += timedelta(seconds=float(self.rng.uniform(60, 240)))
        data, meta, cam, conf = render_clip(kind, t, self.rng, code)
        if code:
            sku = self.pick({"CAM-1-ELECTRO": ["ELE-EARBUDS", "ELE-CABLE-C", "ELE-PWRBANK", "ELE-CHARGER"],
                             "CAM-1-APPAREL": ["APP-SCARF-01", "APP-TSHIRT-M", "APP-SOCKS-3"],
                             "CAM-G-GROCERY": ["8901030865278", "8901725181222", "8901262150040"]}[cam])
            self.at(t - timedelta(seconds=3), svc.cart_event, self.db, self.bus, "pick", customer_code=code, sku=sku,
                    camera_code=cam)
        ev = {"event_uid": uuid.uuid4().hex, "camera_code": cam, "customer_code": code,
              "track_id": int(self.rng.integers(100, 900)),
              "behavior_type": "DAMAGE" if kind == "damage" else "CONCEALMENT", "confidence": round(conf, 3),
              "event_ts": t.timestamp(), "model_name": self.model_name, "pre_event_s": 5.0, "post_event_s": 5.0,
              "details": {"source": "history"}}
        inc, _ = self.at(t, svc.ingest_incident, self.db, self.bus, ev, "edge-01")
        self.at(t + timedelta(seconds=14), svc.attach_clip, self.db, self.bus, ev["event_uid"], data, meta,
                self.media_dir, "edge-01")
        held = False
        if code:     # the customer reaches a till: it is held pending review
            t += timedelta(seconds=float(self.rng.uniform(90, 420)))
            r = self.at(t, svc.check_flag, self.db, self.bus, term, code, cashier)
            held = r["locked"]
        if decide is None:
            return inc, t
        t += timedelta(seconds=float(self.rng.uniform(45, 360)))
        sup = self.pick(self.supers)
        self.at(t, svc.resolve_incident, self.db, self.bus, inc.id, decide, sup, self.pick(NOTES[decide]))
        if code and decide in ("clear", "surrendered", "paid") and held:
            cart = svc.cart_for(self.db, svc.customer_by_code(self.db, code))
            lines = [{"sku": c["sku"], "qty": 1} for c in cart if c.get("sku")]
            if lines:
                t += timedelta(seconds=float(self.rng.uniform(30, 120)))
                self.at(t, svc.checkout, self.db, self.bus, term, code, lines, cashier)
        if decide == "escalate" and held:     # owner releases the till so the queue can move
            t += timedelta(seconds=60)
            for lk in self.db.scalars(sa.select(PosLock).where(PosLock.is_locked.is_(True))):
                self.at(t, svc.override_terminal, self.db, self.bus, self.db.get(svc.PosTerminal, lk.terminal_id).code,
                        sup, "Customer left; escalated to owner, freeing the counter")
        return inc, t


def backfill(db, bus, media_dir, days=7, seed=None, until=None, since=None):
    """Write `days` days of history ending at `until` (default: now) into an empty database, or, with `since`,
    fill the gap between `since` and `until` (a server that was asleep). Returns counts, or None."""
    if since is None and db.scalar(sa.select(sa.func.count()).select_from(SecurityIncident)):
        return None
    rng = np.random.default_rng(seed)
    w = Writer(db, bus, media_dir, rng)
    until = until or datetime.now(timezone.utc)
    end_local = until.astimezone(TZ)
    if since is not None:
        w.next_code = 5000 + int(rng.integers(0, 4000))
        days = max(0, (end_local.date() - since.astimezone(TZ).date()).days)
    counts = {"visits": 0, "incidents": 0}
    for back in range(days, -1, -1):
        day = (end_local - timedelta(days=back)).date()
        start, close = _local(day, OPEN_AT), min(_local(day, CLOSE_AT), until - timedelta(minutes=20))
        if since is not None:
            start = max(start, since)
        if close <= start + timedelta(hours=1):
            continue
        span = (close - start).total_seconds()
        weekend = day.weekday() >= 5
        n_visits = int(rng.integers(45, 70) if weekend else rng.integers(30, 52))
        n_visits = int(n_visits * min(1.0, span / (11.5 * 3600)))
        n_inc = int(rng.integers(2, 6)) if span > 4 * 3600 else int(rng.integers(0, 2))
        n_inc = max(0, int(round(n_inc * min(1.0, span / (11.5 * 3600))))) if since is not None else n_inc
        events = [("visit", start + timedelta(seconds=float(x))) for x in np.sort(rng.uniform(0, span - 1800, n_visits))]
        events += [("incident", start + timedelta(seconds=float(x))) for x in rng.uniform(0, span - 1800, n_inc)]
        unscanned_idx = set(rng.choice(n_visits, size=min(n_visits, int(rng.integers(0, 3))), replace=False).tolist()) \
            if n_visits else set()
        for i, (k, t) in enumerate(sorted(events, key=lambda e: e[1])):
            sp = db.begin_nested()
            try:
                if k == "visit":
                    w.visit(t, unscanned=i in unscanned_idx)
                    counts["visits"] += 1
                else:
                    kind = rng.choice(["conceal", "damage", "ambient"], p=[0.65, 0.2, 0.15])
                    if kind == "ambient":
                        decide = "clear"
                    else:
                        decide = rng.choice(["surrendered", "paid", "clear", "escalate"], p=[0.45, 0.25, 0.25, 0.05])
                    w.incident_visit(t, str(kind), str(decide))
                    counts["incidents"] += 1
                sp.commit()
            except Exception as e:          # one odd visit must not stop the backfill
                log.warning("history: skipped a %s at %s: %s", k, t, e)
                sp.rollback()
        # UNSCANNED incidents from the tills get a supervisor's look too
        for inc in db.scalars(sa.select(SecurityIncident).where(SecurityIncident.behavior_type == "UNSCANNED",
                                                                SecurityIncident.status == "OPEN")):
            when = inc.event_at + timedelta(minutes=float(rng.uniform(5, 50)))
            if when < until:
                w.at(when, svc.resolve_incident, db, bus, inc.id, str(rng.choice(["paid", "clear"])), w.pick(w.supers),
                     "Checked with the cashier at the end of the shift.")
        db.commit()
    log.info("history written: %s", counts)
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    from . import db as dbm
    from .bus import Bus
    from .config import get_settings
    from .seed import seed

    cfg = get_settings()
    dbm.init_schema()
    bus = Bus.connect(cfg.redis_url)
    with dbm.session_scope() as s:
        seed(s)
    with dbm.session_scope() as s:
        print(backfill(s, bus, cfg.media_dir, days=a.days, seed=a.seed) or "history already present: nothing to do")


if __name__ == "__main__":
    main()
